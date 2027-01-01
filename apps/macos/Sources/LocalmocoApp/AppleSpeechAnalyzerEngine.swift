#if compiler(>=6.2)
import AVFoundation
import Foundation
import os
import Speech

/// Modern macOS 26+ on-device streaming ASR engine backed by `SpeechAnalyzer` and
/// `SpeechTranscriber` (zero app download, system-managed Apple Silicon assets).
///
/// Call `prepareIfAvailable()` at launch so `start(languageMode:)` can synchronously
/// verify readiness without blocking the push-to-talk hotkey path; when unavailable or
/// not yet installed, `DictationCoordinator` falls back to `AppleOnDeviceSpeechEngine`.
@available(macOS 26.0, *)
final class AppleSpeechAnalyzerEngine: @unchecked Sendable {
    private struct EngineState: @unchecked Sendable {
        var generation: UInt64 = 0
        var isAssetInstalled: Bool = false
        var targetFormat: AVAudioFormat?
        var audioConverter: AVAudioConverter?
        var inputContinuation: AsyncStream<AnalyzerInput>.Continuation?
        var analyzer: SpeechAnalyzer?
        var consumerTask: Task<Void, Never>?
        var committedSegments: [String] = []
        var latestVolatile: String = ""
        var completedCleanly: Bool = false
        var isFinished: Bool = false
        var finishContinuation: CheckedContinuation<SpeechRecognitionOutput?, Never>?
    }

    private let state = OSAllocatedUnfairLock(initialState: EngineState())

    /// Called on `@MainActor` with `(generation, partialText)` whenever volatile or final words arrive.
    var onPartial: (@MainActor @Sendable (UInt64, String) -> Void)?

    /// Asynchronously checks whether the on-device `en-US` `SpeechTranscriber` asset is
    /// already installed and resolves its preferred `AVAudioFormat`.
    func prepareIfAvailable() {
        Task.detached(priority: .utility) { [weak self] in
            guard let self else { return }
            let locale = Locale(identifier: "en-US")
            guard let supported = await SpeechTranscriber.supportedLocale(equivalentTo: locale) else {
                return
            }
            let probe = SpeechTranscriber(locale: supported, preset: .progressiveTranscription)
            let status = await AssetInventory.status(forModules: [probe])
            guard status == .installed else { return }
            let format = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [probe])
            self.state.withLockUnchecked { s in
                s.isAssetInstalled = (format != nil)
                s.targetFormat = format
                s.audioConverter = nil
            }
        }
    }

    /// Starts a new macOS 26 `SpeechAnalyzer` streaming session if the system asset is ready.
    func start(languageMode: LanguageModeOption) throws -> UInt64 {
        guard languageMode == .english else {
            throw OnDeviceSpeechError.unsupportedLanguageMode
        }

        let isReady: Bool = state.withLockUnchecked { $0.isAssetInstalled && $0.targetFormat != nil }
        guard isReady else {
            throw OnDeviceSpeechError.recognizerUnavailable
        }

        let transcriber = SpeechTranscriber(
            locale: Locale(identifier: "en-US"),
            preset: .progressiveTranscription
        )
        let (stream, continuation) = AsyncStream<AnalyzerInput>.makeStream()
        let analyzer = SpeechAnalyzer(modules: [transcriber])

        let (generation, previousAnalyzer, previousContinuation, previousTask, previousFinish):
            (UInt64, SpeechAnalyzer?, AsyncStream<AnalyzerInput>.Continuation?, Task<Void, Never>?, CheckedContinuation<SpeechRecognitionOutput?, Never>?) =
            state.withLockUnchecked { s in
                let prevAnalyzer = s.analyzer
                let prevCont = s.inputContinuation
                let prevTask = s.consumerTask
                let prevFinish = s.finishContinuation
                s.generation &+= 1
                s.analyzer = analyzer
                s.inputContinuation = continuation
                s.consumerTask = nil
                s.finishContinuation = nil
                s.committedSegments = []
                s.latestVolatile = ""
                s.completedCleanly = false
                s.isFinished = false
                return (s.generation, prevAnalyzer, prevCont, prevTask, prevFinish)
            }

        previousContinuation?.finish()
        previousTask?.cancel()
        previousFinish?.resume(returning: nil)
        if let previousAnalyzer {
            Task { await previousAnalyzer.cancelAndFinishNow() }
        }

        let partialCallback = onPartial
        let consumerTask = Task { [weak self] in
            guard let self else { return }
            do {
                try await analyzer.start(inputSequence: stream)
                for try await result in transcriber.results {
                    guard !Task.isCancelled else { break }
                    let piece = String(result.text.characters)
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    self.handleResult(
                        generation: generation,
                        piece: piece,
                        isFinal: result.isFinal,
                        partialCallback: partialCallback
                    )
                }
                self.markStreamEnded(generation: generation, cleanly: true)
            } catch {
                self.markStreamEnded(generation: generation, cleanly: false)
            }
        }

        state.withLockUnchecked { s in
            if s.generation == generation {
                s.consumerTask = consumerTask
            } else {
                consumerTask.cancel()
            }
        }
        return generation
    }

    /// Converts a live microphone PCM buffer to the analyzer's preferred audio format and yields it.
    func append(buffer: AVAudioPCMBuffer, generation: UInt64) {
        let active: (AsyncStream<AnalyzerInput>.Continuation, AVAudioFormat, AVAudioConverter?)? =
            state.withLockUnchecked { s in
                guard s.generation == generation,
                      let cont = s.inputContinuation,
                      let targetFormat = s.targetFormat
                else { return nil }
                if s.audioConverter?.inputFormat != buffer.format {
                    s.audioConverter = AVAudioConverter(from: buffer.format, to: targetFormat)
                }
                return (cont, targetFormat, s.audioConverter)
            }
        guard let (continuation, targetFormat, converter) = active else { return }

        if buffer.format == targetFormat {
            continuation.yield(AnalyzerInput(buffer: buffer))
            return
        }
        guard let converter,
              let converted = Self.convertBuffer(buffer, using: converter, targetFormat: targetFormat)
        else { return }
        continuation.yield(AnalyzerInput(buffer: converted))
    }

    /// Closes the audio stream, asks `SpeechAnalyzer` to finalize, and waits up to `timeoutMs`.
    func finish(generation: UInt64, timeoutMs: Int = 350) async -> SpeechRecognitionOutput? {
        let active: (SpeechAnalyzer?, AsyncStream<AnalyzerInput>.Continuation?) =
            state.withLockUnchecked { s in
                guard s.generation == generation else { return (nil, nil) }
                let analyzer = s.analyzer
                let cont = s.inputContinuation
                s.inputContinuation = nil
                return (analyzer, cont)
            }

        active.1?.finish()

        if let analyzer = active.0 {
            Task {
                try? await analyzer.finalizeAndFinishThroughEndOfInput()
            }
        }

        return await withCheckedContinuation { continuation in
            let immediate: SpeechRecognitionOutput?? = state.withLockUnchecked { s in
                guard s.generation == generation else { return .some(nil) }
                if s.isFinished {
                    let combined = Self.combinedTranscript(
                        committed: s.committedSegments,
                        volatile: s.latestVolatile
                    )
                    return .some(
                        combined.isEmpty
                            ? nil
                            : SpeechRecognitionOutput(
                                text: combined,
                                confidence: 0.94,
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

            Task { [weak self] in
                try? await Task.sleep(for: .milliseconds(timeoutMs))
                self?.completeFinishIfPending(generation: generation)
            }
        }
    }

    /// Cancels analysis immediately and discards any in-flight hypotheses.
    func cancel() {
        let active: (SpeechAnalyzer?, AsyncStream<AnalyzerInput>.Continuation?, Task<Void, Never>?, CheckedContinuation<SpeechRecognitionOutput?, Never>?) =
            state.withLockUnchecked { s in
                s.generation &+= 1
                let analyzer = s.analyzer
                let cont = s.inputContinuation
                let task = s.consumerTask
                let finish = s.finishContinuation
                s.analyzer = nil
                s.inputContinuation = nil
                s.consumerTask = nil
                s.finishContinuation = nil
                s.committedSegments = []
                s.latestVolatile = ""
                s.completedCleanly = false
                s.isFinished = false
                return (analyzer, cont, task, finish)
            }

        active.1?.finish()
        active.2?.cancel()
        active.3?.resume(returning: nil)
        if let analyzer = active.0 {
            Task { await analyzer.cancelAndFinishNow() }
        }
    }

    private func handleResult(
        generation: UInt64,
        piece: String,
        isFinal: Bool,
        partialCallback: (@MainActor @Sendable (UInt64, String) -> Void)?
    ) {
        let preview: String? = state.withLockUnchecked { s in
            guard s.generation == generation else { return nil }
            if isFinal {
                if !piece.isEmpty {
                    s.committedSegments.append(piece)
                }
                s.latestVolatile = ""
            } else {
                s.latestVolatile = piece
            }
            let combined = Self.combinedTranscript(
                committed: s.committedSegments,
                volatile: s.latestVolatile
            )
            return combined.isEmpty ? nil : combined
        }

        if let preview, let partialCallback {
            Task { @MainActor in
                partialCallback(generation, preview)
            }
        }
    }

    private func markStreamEnded(generation: UInt64, cleanly: Bool) {
        let pending: (CheckedContinuation<SpeechRecognitionOutput?, Never>, SpeechRecognitionOutput?)? =
            state.withLockUnchecked { s in
                guard s.generation == generation else { return nil }
                s.isFinished = true
                s.completedCleanly = cleanly
                guard let cont = s.finishContinuation else { return nil }
                s.finishContinuation = nil
                let combined = Self.combinedTranscript(
                    committed: s.committedSegments,
                    volatile: s.latestVolatile
                )
                let out = combined.isEmpty
                    ? nil
                    : SpeechRecognitionOutput(
                        text: combined,
                        confidence: 0.94,
                        isFinal: cleanly
                    )
                return (cont, out)
            }

        if let (cont, out) = pending {
            cont.resume(returning: out)
        }
    }

    private func completeFinishIfPending(generation: UInt64) {
        let pending: (CheckedContinuation<SpeechRecognitionOutput?, Never>, SpeechRecognitionOutput?)? =
            state.withLockUnchecked { s in
                guard s.generation == generation, let cont = s.finishContinuation else { return nil }
                s.finishContinuation = nil
                let combined = Self.combinedTranscript(
                    committed: s.committedSegments,
                    volatile: s.latestVolatile
                )
                let out = combined.isEmpty
                    ? nil
                    : SpeechRecognitionOutput(text: combined, confidence: 0.90, isFinal: false)
                return (cont, out)
            }

        if let (cont, out) = pending {
            cont.resume(returning: out)
        }
    }

    private static func convertBuffer(
        _ input: AVAudioPCMBuffer,
        using converter: AVAudioConverter,
        targetFormat: AVAudioFormat
    ) -> AVAudioPCMBuffer? {
        let ratio = targetFormat.sampleRate / input.format.sampleRate
        let capacity = max(1, AVAudioFrameCount(ceil(Double(input.frameLength) * ratio)))
        guard let outBuffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: capacity) else {
            return nil
        }

        final class InputBox: @unchecked Sendable {
            var consumed = false
            let buffer: AVAudioPCMBuffer
            init(_ buffer: AVAudioPCMBuffer) { self.buffer = buffer }
        }
        let box = InputBox(input)
        var error: NSError?
        let status = converter.convert(to: outBuffer, error: &error) { _, outStatus in
            if box.consumed {
                outStatus.pointee = .noDataNow
                return nil
            }
            box.consumed = true
            outStatus.pointee = .haveData
            return box.buffer
        }
        guard error == nil, status == .haveData || status == .inputRanDry, outBuffer.frameLength > 0 else {
            return nil
        }
        return outBuffer
    }

    private static func combinedTranscript(committed: [String], volatile: String) -> String {
        var parts = committed.filter { !$0.isEmpty }
        let trimmedVolatile = volatile.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedVolatile.isEmpty {
            parts.append(trimmedVolatile)
        }
        return parts.joined(separator: " ")
    }
}
#endif
