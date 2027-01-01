import AVFoundation
import Foundation
import os

enum AudioCaptureError: Error, Sendable {
    case invalidHardwareFormat
    case converterUnavailable
}

/// Captures live microphone audio via `AVAudioEngine`, computes normalized RMS amplitude
/// for the Liquid Mercury Ribbon, and accumulates 16 kHz mono PCM samples.
///
/// TODO(M2c): Stream 16 kHz frames directly into `localmoco-core`'s lock-free `rtrb` ring buffer
/// once UniFFI (`localmoco-ffi`) is linked.
final class AudioCaptureService: @unchecked Sendable {
    private struct CaptureBufferState {
        var isCapturing = false
        var generation: UInt64 = 0
        var samples16k: [Float] = []
        var lastAmplitudeDispatchTime: TimeInterval = 0
    }

    private let engine = AVAudioEngine()
    private let state = OSAllocatedUnfairLock(initialState: CaptureBufferState())

    /// Called on the main actor with `(generation, amplitude)` where amplitude is in `0.0...1.0`.
    var onAmplitude: (@MainActor @Sendable (UInt64, Double) -> Void)?

    /// Called synchronously on the audio tap thread with each live PCM buffer for streaming ASR.
    var onAudioBuffer: (@Sendable (AVAudioPCMBuffer) -> Void)?

    /// Called synchronously on the audio tap thread with pre-converted 16 kHz mono float samples
    /// (zero extra allocations or conversions on the tap thread).
    var onSamples16k: (@Sendable (UnsafeBufferPointer<Float>) -> Void)?

    /// Enumerates connected audio input devices using `AVCaptureDevice.DiscoverySession`.
    static func availableInputDeviceNames() -> [String] {
        let session = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.microphone, .external],
            mediaType: .audio,
            position: .unspecified
        )
        let names = session.devices.map(\.localizedName)
        return names.isEmpty ? ["System Default Microphone"] : names
    }

    /// Starts live microphone capture and returns the session generation token.
    @discardableResult
    func start() throws -> UInt64 {
        let inputNode = engine.inputNode
        let hwFormat = inputNode.outputFormat(forBus: 0)
        guard hwFormat.sampleRate > 0, hwFormat.channelCount > 0 else {
            throw AudioCaptureError.invalidHardwareFormat
        }

        guard let targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 16_000,
            channels: 1,
            interleaved: false
        ),
              let converter = AVAudioConverter(from: hwFormat, to: targetFormat)
        else {
            throw AudioCaptureError.converterUnavailable
        }

        let generation: UInt64 = state.withLock { s in
            s.generation &+= 1
            s.isCapturing = true
            s.samples16k.removeAll(keepingCapacity: true)
            if s.samples16k.capacity < 16_000 * 30 {
                s.samples16k.reserveCapacity(16_000 * 30)
            }
            s.lastAmplitudeDispatchTime = 0
            return s.generation
        }

        // Pre-allocate the conversion output buffer once outside the tap callback.
        let tapFrames: AVAudioFrameCount = 1_024
        let ratio = targetFormat.sampleRate / hwFormat.sampleRate
        let maxOutFrames = AVAudioFrameCount(max(64.0, ceil(Double(tapFrames) * ratio * 2.0)))
        let reusableOutBuffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: maxOutFrames)
        let amplitudeCallback = onAmplitude
        let bufferCallback = onAudioBuffer
        let samplesCallback = onSamples16k

        inputNode.installTap(onBus: 0, bufferSize: tapFrames, format: hwFormat) { [weak self] buffer, _ in
            guard let self else { return }
            bufferCallback?(buffer)
            let rms = Self.computeRMS(buffer: buffer)
            let now = ProcessInfo.processInfo.systemUptime

            let shouldDispatchAmplitude: Bool = self.state.withLock { s in
                guard s.isCapturing, s.generation == generation else { return false }
                if now - s.lastAmplitudeDispatchTime >= (1.0 / 30.0) {
                    s.lastAmplitudeDispatchTime = now
                    return true
                }
                return false
            }

            if shouldDispatchAmplitude, let amplitudeCallback {
                Task { @MainActor in
                    amplitudeCallback(generation, rms)
                }
            }

            if let outBuffer = reusableOutBuffer {
                Self.convertAndAppendAllFrames(
                    buffer: buffer,
                    outBuffer: outBuffer,
                    converter: converter
                ) { ptr in
                    samplesCallback?(ptr)
                    self.state.withLockUnchecked { s in
                        if s.isCapturing && s.generation == generation {
                            s.samples16k.append(contentsOf: ptr)
                        }
                    }
                }
            }
        }

        do {
            engine.prepare()
            try engine.start()
            return generation
        } catch {
            _ = stopInternal(returnSamples: false)
            throw error
        }
    }

    /// Stops capture and returns all accumulated 16 kHz mono PCM samples.
    func stopAndDrainSamples() -> [Float] {
        stopInternal(returnSamples: true)
    }

    /// Stops capture and immediately discards all buffered audio (used on `Esc` cancel).
    func stopAndDiscard() {
        _ = stopInternal(returnSamples: false)
    }

    private func stopInternal(returnSamples: Bool) -> [Float] {
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()

        return state.withLock { s in
            s.isCapturing = false
            s.generation &+= 1
            if returnSamples {
                let drained = s.samples16k
                s.samples16k = []
                return drained
            } else {
                s.samples16k.removeAll(keepingCapacity: false)
                return []
            }
        }
    }

    private static func computeRMS(buffer: AVAudioPCMBuffer) -> Double {
        guard let channelData = buffer.floatChannelData else { return 0.0 }
        let frameLength = Int(buffer.frameLength)
        guard frameLength > 0 else { return 0.0 }

        let samples = channelData[0]
        var sumSq: Double = 0.0
        for i in 0..<frameLength {
            let v = Double(samples[i])
            sumSq += v * v
        }
        let rms = sqrt(sumSq / Double(frameLength))
        return min(1.0, max(0.0, rms * 5.5))
    }

    /// Drains all frames from `buffer` into `outBuffer` in a loop so larger-than-requested
    /// CoreAudio tap buffers are never truncated while reusing a single pre-allocated buffer.
    private static func convertAndAppendAllFrames(
        buffer: AVAudioPCMBuffer,
        outBuffer: AVAudioPCMBuffer,
        converter: AVAudioConverter,
        append: (UnsafeBufferPointer<Float>) -> Void
    ) {
        var suppliedInput = false
        while true {
            outBuffer.frameLength = outBuffer.frameCapacity
            var error: NSError?
            let status = converter.convert(to: outBuffer, error: &error) { _, outStatus in
                if suppliedInput {
                    outStatus.pointee = .noDataNow
                    return nil
                }
                suppliedInput = true
                outStatus.pointee = .haveData
                return buffer
            }

            guard error == nil else { break }

            let count = Int(outBuffer.frameLength)
            if count > 0, let channelData = outBuffer.floatChannelData {
                append(UnsafeBufferPointer(start: channelData[0], count: count))
            }

            if status == .endOfStream || status == .error || count == 0 {
                break
            }
            if suppliedInput && count < Int(outBuffer.frameCapacity) {
                break
            }
        }
    }
}
