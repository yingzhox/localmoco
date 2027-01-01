import AVFoundation
import Foundation
import os
import Speech

struct SpeechRecognitionOutput: Sendable {
    let text: String
    let confidence: Float
    /// `true` only when the recognizer delivered a final result without error.
    /// Partial/timeout/error hypotheses set `isFinal = false` so callers avoid auto-inserting incomplete text.
    let isFinal: Bool
}

enum OnDeviceSpeechError: Error, Sendable {
    case unauthorized
    case recognizerUnavailable
    case onDeviceUnsupported
    case unsupportedLanguageMode
}

/// 100% on-device macOS streaming ASR engine backed by `SFSpeechRecognizer`
/// (`requiresOnDeviceRecognition = true`).
///
/// Streams live partial hypotheses while the user holds the hotkey and returns the
/// finalized transcript with a bounded tail timeout so hotkey-release latency stays low.
final class AppleOnDeviceSpeechEngine: @unchecked Sendable {
    private struct EngineState: @unchecked Sendable {
        var generation: UInt64 = 0
        var request: SFSpeechAudioBufferRecognitionRequest?
        var task: SFSpeechRecognitionTask?
        var latestText: String = ""
        var latestConfidence: Float = 0.90
        var isFinal: Bool = false
        var completedCleanly: Bool = false
        var finishContinuation: CheckedContinuation<SpeechRecognitionOutput?, Never>?
    }

    private let state = OSAllocatedUnfairLock(initialState: EngineState())

    /// Called on `@MainActor` with `(generation, partialText)` whenever new partial words arrive.
    var onPartial: (@MainActor @Sendable (UInt64, String) -> Void)?

    /// Starts a new 100% on-device streaming recognition session and returns its generation token.
    func start(languageMode: LanguageModeOption) throws -> UInt64 {
        guard SFSpeechRecognizer.authorizationStatus() == .authorized else {
            throw OnDeviceSpeechError.unauthorized
        }

        guard let locale = Self.supportedLocale(for: languageMode) else {
            throw OnDeviceSpeechError.unsupportedLanguageMode
        }
        guard let recognizer = SFSpeechRecognizer(locale: locale), recognizer.isAvailable else {
            throw OnDeviceSpeechError.recognizerUnavailable
        }
        guard recognizer.supportsOnDeviceRecognition else {
            throw OnDeviceSpeechError.onDeviceUnsupported
        }

        let request = SFSpeechAudioBufferRecognitionRequest()
        request.requiresOnDeviceRecognition = true
        request.shouldReportPartialResults = true
        request.addsPunctuation = true

        let generation: UInt64 = state.withLockUnchecked { s in
            s.task?.cancel()
            s.request?.endAudio()
            if let cont = s.finishContinuation {
                s.finishContinuation = nil
                cont.resume(returning: nil)
            }
            s.generation &+= 1
            s.request = request
            s.task = nil
            s.latestText = ""
            s.latestConfidence = 0.90
            s.isFinal = false
            s.completedCleanly = false
            return s.generation
        }

        let partialCallback = onPartial
        let task = recognizer.recognitionTask(with: request) { [weak self] result, error in
            guard let self else { return }
            self.handleRecognitionEvent(
                generation: generation,
                result: result,
                error: error,
                partialCallback: partialCallback
            )
        }

        state.withLockUnchecked { s in
            if s.generation == generation {
                s.task = task
            } else {
                task.cancel()
            }
        }
        return generation
    }

    /// Feeds a live microphone audio buffer into the active on-device recognizer.
    func append(buffer: AVAudioPCMBuffer, generation: UInt64) {
        let activeRequest: SFSpeechAudioBufferRecognitionRequest? = state.withLockUnchecked { s in
            guard s.generation == generation else { return nil }
            return s.request
        }
        activeRequest?.append(buffer)
    }

    /// Fallback path: transcribes already-captured 16 kHz mono samples via `SFSpeechRecognizer`
    /// if the modern macOS 26 `SpeechAnalyzer` fails asynchronously during startup.
    func transcribeBuffered(
        samples16k: [Float],
        languageMode: LanguageModeOption,
        timeoutMs: Int = 800
    ) async -> SpeechRecognitionOutput? {
        guard !samples16k.isEmpty,
              let format = AVAudioFormat(
                  commonFormat: .pcmFormatFloat32,
                  sampleRate: 16_000,
                  channels: 1,
                  interleaved: false
              ),
              let buffer = AVAudioPCMBuffer(
                  pcmFormat: format,
                  frameCapacity: AVAudioFrameCount(samples16k.count)
              ),
              let channelData = buffer.floatChannelData
        else {
            return nil
        }

        buffer.frameLength = AVAudioFrameCount(samples16k.count)
        samples16k.withUnsafeBufferPointer { src in
            if let base = src.baseAddress {
                channelData[0].update(from: base, count: samples16k.count)
            }
        }

        guard let gen = try? start(languageMode: languageMode) else {
            return nil
        }
        append(buffer: buffer, generation: gen)
        return await finish(generation: gen, timeoutMs: timeoutMs)
    }

    /// Ends audio input and waits up to `timeoutMs` for the final transcript,
    /// falling back gracefully to the latest streaming partial hypothesis.
    func finish(generation: UInt64, timeoutMs: Int = 350) async -> SpeechRecognitionOutput? {
        let requestToEnd: SFSpeechAudioBufferRecognitionRequest? = state.withLockUnchecked { s in
            guard s.generation == generation else { return nil }
            return s.request
        }
        requestToEnd?.endAudio()

        return await withCheckedContinuation { continuation in
            let immediate: SpeechRecognitionOutput?? = state.withLockUnchecked { s in
                guard s.generation == generation else { return .some(nil) }
                if s.isFinal {
                    let text = s.latestText.trimmingCharacters(in: .whitespacesAndNewlines)
                    return .some(
                        text.isEmpty
                            ? nil
                            : SpeechRecognitionOutput(
                                text: text,
                                confidence: s.latestConfidence,
                                isFinal: s.completedCleanly
                            )
                    )
                }
                s.finishContinuation = continuation
                return .none
            }

            if let resolved = immediate {
                continuation.resume(returning: resolved)
                return
            }

            // Bounded tail timeout so hotkey release never stalls waiting on Speech framework.
            Task { [weak self] in
                try? await Task.sleep(for: .milliseconds(timeoutMs))
                self?.completeFinishIfPending(generation: generation)
            }
        }
    }

    /// Immediately cancels recognition and discards any in-flight hypotheses.
    func cancel() {
        let toCancel: (SFSpeechAudioBufferRecognitionRequest?, SFSpeechRecognitionTask?, CheckedContinuation<SpeechRecognitionOutput?, Never>?) =
            state.withLockUnchecked { s in
                s.generation &+= 1
                let req = s.request
                let task = s.task
                let cont = s.finishContinuation
                s.request = nil
                s.task = nil
                s.finishContinuation = nil
                s.latestText = ""
                s.isFinal = false
                s.completedCleanly = false
                return (req, task, cont)
            }

        toCancel.0?.endAudio()
        toCancel.1?.cancel()
        toCancel.2?.resume(returning: nil)
    }

    private func handleRecognitionEvent(
        generation: UInt64,
        result: SFSpeechRecognitionResult?,
        error: Error?,
        partialCallback: (@MainActor @Sendable (UInt64, String) -> Void)?
    ) {
        var partialToEmit: String?
        var continuationToResume: (CheckedContinuation<SpeechRecognitionOutput?, Never>, SpeechRecognitionOutput?)?

        state.withLockUnchecked { s in
            guard s.generation == generation else { return }

            if let result {
                let text = result.bestTranscription.formattedString
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if !text.isEmpty {
                    s.latestText = text
                    s.latestConfidence = Self.averageConfidence(for: result.bestTranscription)
                    if !result.isFinal {
                        partialToEmit = text
                    }
                }
                if result.isFinal && error == nil {
                    s.isFinal = true
                    s.completedCleanly = true
                    if let cont = s.finishContinuation {
                        s.finishContinuation = nil
                        let out = s.latestText.isEmpty
                            ? nil
                            : SpeechRecognitionOutput(
                                text: s.latestText,
                                confidence: s.latestConfidence,
                                isFinal: true
                            )
                        continuationToResume = (cont, out)
                    }
                }
            }

            if error != nil {
                s.isFinal = true
                s.completedCleanly = false
                if let cont = s.finishContinuation {
                    s.finishContinuation = nil
                    let out = s.latestText.isEmpty
                        ? nil
                        : SpeechRecognitionOutput(
                            text: s.latestText,
                            confidence: s.latestConfidence,
                            isFinal: false
                        )
                    continuationToResume = (cont, out)
                }
            }
        }

        if let text = partialToEmit, let partialCallback {
            Task { @MainActor in
                partialCallback(generation, text)
            }
        }
        if let (cont, output) = continuationToResume {
            cont.resume(returning: output)
        }
    }

    private func completeFinishIfPending(generation: UInt64) {
        let pending: (CheckedContinuation<SpeechRecognitionOutput?, Never>, SpeechRecognitionOutput?)? =
            state.withLockUnchecked { s in
                guard s.generation == generation, let cont = s.finishContinuation else { return nil }
                s.finishContinuation = nil
                let text = s.latestText.trimmingCharacters(in: .whitespacesAndNewlines)
                let out = text.isEmpty
                    ? nil
                    : SpeechRecognitionOutput(text: text, confidence: s.latestConfidence, isFinal: false)
                return (cont, out)
            }

        if let (cont, output) = pending {
            cont.resume(returning: output)
        }
    }

    private static func averageConfidence(for transcription: SFTranscription) -> Float {
        let confidences = transcription.segments.map(\.confidence).filter { $0 > 0 }
        guard !confidences.isEmpty else { return 0.90 }
        let sum = confidences.reduce(0, +)
        return sum / Float(confidences.count)
    }

    /// Apple's `SFSpeechRecognizer` binds to one fixed locale per instance and does not
    /// perform true multilingual auto-detection or bilingual code-switching.
    private static func supportedLocale(for mode: LanguageModeOption) -> Locale? {
        switch mode {
        case .english:
            Locale(identifier: "en-US")
        case .autoDetect, .codeSwitchZhEn:
            nil
        }
    }
}
