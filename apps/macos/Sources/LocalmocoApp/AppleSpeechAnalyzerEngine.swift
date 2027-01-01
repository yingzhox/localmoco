#if compiler(>=6.2)
import AVFoundation
import Foundation
import os
import Speech

/// Modern macOS 26+ on-device streaming ASR engine backed by `SpeechAnalyzer` and
/// `SpeechTranscriber` (zero app download, system-managed Apple Silicon assets).
///
/// Audio tap handoff is allocation-free: `appendSamples16k` copies pre-converted 16 kHz floats
/// into a preallocated bounded circular buffer and wakes a consumer task that handles format
/// conversion and feeds a bounded `AsyncStream<AnalyzerInput>`.
@available(macOS 26.0, *)
final class AppleSpeechAnalyzerEngine: @unchecked Sendable {
    private static let ringCapacity = 16_000 * 4 // 4 seconds bounded preallocated ring
    private static let consumerChunkSize = 1_600 // 100 ms chunks

    private struct EngineState: @unchecked Sendable {
        var generation: UInt64 = 0
        var isAssetInstalled: Bool = false
        var targetFormat: AVAudioFormat?
        var ringBuffer: [Float] = Array(repeating: 0, count: AppleSpeechAnalyzerEngine.ringCapacity)
        var ringReadIndex: Int = 0
        var ringWriteIndex: Int = 0
        var ringCount: Int = 0
        var wakeupContinuation: AsyncStream<Void>.Continuation?
        var analyzer: SpeechAnalyzer?
        var feederTask: Task<Void, Never>?
        var consumerTask: Task<Void, Never>?
        var committedSegments: [String] = []
        var latestVolatile: String = ""
        var completedCleanly: Bool = false
        var startupFailed: Bool = false
        var droppedAudio: Bool = false
        var isFinished: Bool = false
        var finishContinuation: CheckedContinuation<SpeechRecognitionOutput?, Never>?
    }

    private let state = OSAllocatedUnfairLock(initialState: EngineState())

    /// Called on `@MainActor` with `(generation, partialText)` whenever volatile or final words arrive.
    var onPartial: (@MainActor @Sendable (UInt64, String) -> Void)?

    /// Called on `@MainActor` whenever `SpeechAnalyzer` readiness changes.
    var onReadinessChanged: (@MainActor @Sendable (Bool) -> Void)?

    /// Asynchronously checks whether the on-device `en-US` `SpeechTranscriber` asset is
    /// already installed and resolves its preferred `AVAudioFormat`.
    func prepareIfAvailable() {
        let readinessCallback = onReadinessChanged
        Task.detached(priority: .utility) { [weak self] in
            guard let self else { return }
            let locale = Locale(identifier: "en-US")
            let ready: Bool
            var resolvedFormat: AVAudioFormat?

            if let supported = await SpeechTranscriber.supportedLocale(equivalentTo: locale) {
                let probe = SpeechTranscriber(locale: supported, preset: .progressiveTranscription)
                let status = await AssetInventory.status(forModules: [probe])
                if status == .installed {
                    resolvedFormat = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [probe])
                }
            }
            ready = (resolvedFormat != nil)

            self.state.withLockUnchecked { s in
                s.isAssetInstalled = ready
                s.targetFormat = resolvedFormat
            }
            if let readinessCallback {
                await MainActor.run {
                    readinessCallback(ready)
                }
            }
        }
    }

    /// Starts a new macOS 26 `SpeechAnalyzer` streaming session if the system asset is ready.
    func start(languageMode: LanguageModeOption) throws -> UInt64 {
        guard languageMode == .english else {
            throw OnDeviceSpeechError.unsupportedLanguageMode
        }

        let targetFormat: AVAudioFormat? = state.withLockUnchecked { s in
            s.isAssetInstalled ? s.targetFormat : nil
        }
        guard let targetFormat else {
            throw OnDeviceSpeechError.recognizerUnavailable
        }

        let transcriber = SpeechTranscriber(
            locale: Locale(identifier: "en-US"),
            preset: .progressiveTranscription
        )
        let (analyzerStream, analyzerContinuation) = AsyncStream<AnalyzerInput>.makeStream(
            bufferingPolicy: .bufferingNewest(32)
        )
        let (wakeupStream, wakeupContinuation) = AsyncStream<Void>.makeStream(
            bufferingPolicy: .bufferingNewest(1)
        )
        let analyzer = SpeechAnalyzer(modules: [transcriber])

        let (generation, previousAnalyzer, previousWakeup, previousFeeder, previousConsumer, previousFinish):
            (UInt64, SpeechAnalyzer?, AsyncStream<Void>.Continuation?, Task<Void, Never>?, Task<Void, Never>?, CheckedContinuation<SpeechRecognitionOutput?, Never>?) =
            state.withLockUnchecked { s in
                let prevAnalyzer = s.analyzer
                let prevWakeup = s.wakeupContinuation
                let prevFeeder = s.feederTask
                let prevConsumer = s.consumerTask
                let prevFinish = s.finishContinuation
                s.generation &+= 1
                s.ringReadIndex = 0
                s.ringWriteIndex = 0
                s.ringCount = 0
                s.analyzer = analyzer
                s.wakeupContinuation = wakeupContinuation
                s.feederTask = nil
                s.consumerTask = nil
                s.finishContinuation = nil
                s.committedSegments = []
                s.latestVolatile = ""
                s.completedCleanly = false
                s.startupFailed = false
                s.droppedAudio = false
                s.isFinished = false
                return (s.generation, prevAnalyzer, prevWakeup, prevFeeder, prevConsumer, prevFinish)
            }

        previousWakeup?.finish()
        previousFeeder?.cancel()
        previousConsumer?.cancel()
        previousFinish?.resume(returning: nil)
        if let previousAnalyzer {
            Task { await previousAnalyzer.cancelAndFinishNow() }
        }

        // Consumer-side feeder task: drains preallocated 16 kHz ring buffer and converts off the audio tap.
        let feederTask = Task.detached(priority: .userInitiated) { [weak self] in
            defer { analyzerContinuation.finish() }
            guard let self,
                  let sourceFormat = AVAudioFormat(
                      commonFormat: .pcmFormatFloat32,
                      sampleRate: 16_000,
                      channels: 1,
                      interleaved: false
                  )
            else { return }

            let converter = (sourceFormat == targetFormat)
                ? nil
                : AVAudioConverter(from: sourceFormat, to: targetFormat)
            var scratch = [Float](repeating: 0, count: Self.consumerChunkSize)

            let drainAllPending = {
                while !Task.isCancelled {
                    let count = self.drainRing(generation: generation, into: &scratch)
                    guard count > 0 else { break }
                    if let pcm = Self.makeTargetBuffer(
                        samples: scratch,
                        count: count,
                        sourceFormat: sourceFormat,
                        targetFormat: targetFormat,
                        converter: converter
                    ) {
                        if case .dropped = analyzerContinuation.yield(AnalyzerInput(buffer: pcm)) {
                            self.state.withLockUnchecked { s in
                                if s.generation == generation {
                                    s.droppedAudio = true
                                }
                            }
                        }
                    }
                }
            }

            for await _ in wakeupStream {
                if Task.isCancelled { break }
                drainAllPending()
            }
            if !Task.isCancelled {
                drainAllPending()
            }
        }

        let partialCallback = onPartial
        let consumerTask = Task { [weak self] in
            guard let self else { return }
            do {
                try await analyzer.start(inputSequence: analyzerStream)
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
                self.markStreamEnded(generation: generation, cleanly: true, startupFailed: false)
            } catch {
                let isCurrentGeneration: Bool = self.state.withLockUnchecked {
                    $0.generation == generation
                }
                guard isCurrentGeneration, !Task.isCancelled else { return }
                self.markStreamEnded(generation: generation, cleanly: false, startupFailed: true)
                // Re-probe asset readiness instead of permanently disabling SpeechAnalyzer on a transient error.
                self.prepareIfAvailable()
            }
        }

        state.withLockUnchecked { s in
            if s.generation == generation {
                s.feederTask = feederTask
                s.consumerTask = consumerTask
            } else {
                feederTask.cancel()
                consumerTask.cancel()
            }
        }
        return generation
    }

    /// Allocation-free audio-tap handoff: copies 16 kHz mono samples into the preallocated ring.
    func appendSamples16k(_ samples: UnsafeBufferPointer<Float>, generation: UInt64) {
        guard !samples.isEmpty else { return }
        let wakeup: AsyncStream<Void>.Continuation? = state.withLockUnchecked { s in
            guard s.generation == generation, let cont = s.wakeupContinuation else { return nil }
            let capacity = s.ringBuffer.count
            for sample in samples {
                s.ringBuffer[s.ringWriteIndex] = sample
                s.ringWriteIndex = (s.ringWriteIndex + 1) % capacity
                if s.ringCount == capacity {
                    s.droppedAudio = true
                    s.ringReadIndex = (s.ringReadIndex + 1) % capacity
                } else {
                    s.ringCount += 1
                }
            }
            return cont
        }
        wakeup?.yield(())
    }

    /// Closes the audio stream, asks `SpeechAnalyzer` to finalize, and waits up to `timeoutMs`.
    /// Returns `nil` when startup failed so the coordinator can fall back to `SFSpeechRecognizer`.
    func finish(generation: UInt64, timeoutMs: Int = 350) async -> SpeechRecognitionOutput? {
        let active: (SpeechAnalyzer?, AsyncStream<Void>.Continuation?, Task<Void, Never>?) =
            state.withLockUnchecked { s in
                guard s.generation == generation else { return (nil, nil, nil) }
                let analyzer = s.analyzer
                let wakeup = s.wakeupContinuation
                let feeder = s.feederTask
                s.wakeupContinuation = nil
                return (analyzer, wakeup, feeder)
            }

        active.1?.finish()
        _ = await active.2?.value

        if let analyzer = active.0 {
            Task {
                try? await analyzer.finalizeAndFinishThroughEndOfInput()
            }
        }

        return await withCheckedContinuation { continuation in
            let immediate: SpeechRecognitionOutput?? = state.withLockUnchecked { s in
                guard s.generation == generation else { return .some(nil) }
                if s.isFinished {
                    if s.startupFailed || s.droppedAudio {
                        return .some(nil)
                    }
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
        let active: (SpeechAnalyzer?, AsyncStream<Void>.Continuation?, Task<Void, Never>?, Task<Void, Never>?, CheckedContinuation<SpeechRecognitionOutput?, Never>?) =
            state.withLockUnchecked { s in
                s.generation &+= 1
                let analyzer = s.analyzer
                let wakeup = s.wakeupContinuation
                let feeder = s.feederTask
                let consumer = s.consumerTask
                let finish = s.finishContinuation
                s.analyzer = nil
                s.wakeupContinuation = nil
                s.feederTask = nil
                s.consumerTask = nil
                s.finishContinuation = nil
                s.ringReadIndex = 0
                s.ringWriteIndex = 0
                s.ringCount = 0
                s.committedSegments = []
                s.latestVolatile = ""
                s.completedCleanly = false
                s.startupFailed = false
                s.droppedAudio = false
                s.isFinished = false
                return (analyzer, wakeup, feeder, consumer, finish)
            }

        active.1?.finish()
        active.2?.cancel()
        active.3?.cancel()
        active.4?.resume(returning: nil)
        if let analyzer = active.0 {
            Task { await analyzer.cancelAndFinishNow() }
        }
    }

    private func drainRing(generation: UInt64, into destination: inout [Float]) -> Int {
        state.withLockUnchecked { s in
            guard s.generation == generation, s.ringCount > 0 else { return 0 }
            let count = min(destination.count, s.ringCount)
            let capacity = s.ringBuffer.count
            for i in 0..<count {
                destination[i] = s.ringBuffer[s.ringReadIndex]
                s.ringReadIndex = (s.ringReadIndex + 1) % capacity
            }
            s.ringCount -= count
            return count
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

    private func markStreamEnded(generation: UInt64, cleanly: Bool, startupFailed: Bool) {
        let pending: (CheckedContinuation<SpeechRecognitionOutput?, Never>, SpeechRecognitionOutput?)? =
            state.withLockUnchecked { s in
                guard s.generation == generation else { return nil }
                s.isFinished = true
                s.completedCleanly = cleanly
                s.startupFailed = startupFailed
                guard let cont = s.finishContinuation else { return nil }
                s.finishContinuation = nil
                if startupFailed || s.droppedAudio {
                    return (cont, nil)
                }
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
                if s.startupFailed || s.droppedAudio {
                    return (cont, nil)
                }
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

    private static func makeTargetBuffer(
        samples: [Float],
        count: Int,
        sourceFormat: AVAudioFormat,
        targetFormat: AVAudioFormat,
        converter: AVAudioConverter?
    ) -> AVAudioPCMBuffer? {
        guard let srcBuffer = AVAudioPCMBuffer(
            pcmFormat: sourceFormat,
            frameCapacity: AVAudioFrameCount(count)
        ),
              let srcChannel = srcBuffer.floatChannelData
        else { return nil }

        srcBuffer.frameLength = AVAudioFrameCount(count)
        samples.withUnsafeBufferPointer { ptr in
            if let base = ptr.baseAddress {
                srcChannel[0].update(from: base, count: count)
            }
        }

        if sourceFormat == targetFormat {
            return srcBuffer
        }

        guard let converter else { return nil }
        let ratio = targetFormat.sampleRate / sourceFormat.sampleRate
        let capacity = max(1, AVAudioFrameCount(ceil(Double(count) * ratio)))
        guard let outBuffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: capacity) else {
            return nil
        }

        final class InputBox: @unchecked Sendable {
            var consumed = false
            let buffer: AVAudioPCMBuffer
            init(_ buffer: AVAudioPCMBuffer) { self.buffer = buffer }
        }
        let box = InputBox(srcBuffer)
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
