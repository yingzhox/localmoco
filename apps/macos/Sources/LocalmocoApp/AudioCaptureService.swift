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
        var retainSamples16k = true
        var receivedAnyAudio = false
        var latestAmplitude: Double = 0.0
        var samples16k: [Float] = []
    }

    private let engine = AVAudioEngine()
    private let state = OSAllocatedUnfairLock(initialState: CaptureBufferState())

    /// Called synchronously on the audio tap thread with each live PCM buffer for streaming ASR.
    var onAudioBuffer: (@Sendable (AVAudioPCMBuffer) -> Void)?

    /// Called synchronously on the audio tap thread with pre-converted 16 kHz mono float samples
    /// (zero extra allocations or conversions on the tap thread).
    var onSamples16k: (@Sendable (UnsafeBufferPointer<Float>) -> Void)?

    /// Reads the latest normalized RMS amplitude (`0.0...1.0`) for `generation` without
    /// spawning Swift `Task`s from the real-time CoreAudio tap callback.
    func currentAmplitude(for generation: UInt64) -> Double? {
        state.withLock { s in
            guard s.isCapturing, s.generation == generation else { return nil }
            return s.latestAmplitude
        }
    }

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
    /// Set `retainSamples16k = false` when a streaming recognizer consumes `onAudioBuffer` directly
    /// and no buffered 16 kHz PCM fallback is needed, avoiding the 1.92 MB accumulation buffer.
    @discardableResult
    func start(retainSamples16k: Bool = true) throws -> UInt64 {
        let inputNode = engine.inputNode
        let hwFormat = inputNode.outputFormat(forBus: 0)
        guard hwFormat.sampleRate > 0, hwFormat.channelCount > 0 else {
            throw AudioCaptureError.invalidHardwareFormat
        }

        let needs16kConversion = retainSamples16k || onSamples16k != nil
        var converter: AVAudioConverter?
        var reusableOutBuffer: AVAudioPCMBuffer?
        let tapFrames: AVAudioFrameCount = 1_024

        if needs16kConversion {
            guard let targetFormat = AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: 16_000,
                channels: 1,
                interleaved: false
            ),
                  let createdConverter = AVAudioConverter(from: hwFormat, to: targetFormat)
            else {
                throw AudioCaptureError.converterUnavailable
            }
            converter = createdConverter
            let ratio = targetFormat.sampleRate / hwFormat.sampleRate
            let maxOutFrames = AVAudioFrameCount(max(64.0, ceil(Double(tapFrames) * ratio * 2.0)))
            reusableOutBuffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: maxOutFrames)
        }

        let generation: UInt64 = state.withLock { s in
            s.generation &+= 1
            s.isCapturing = true
            s.retainSamples16k = retainSamples16k
            s.receivedAnyAudio = false
            s.latestAmplitude = 0.0
            s.samples16k.removeAll(keepingCapacity: retainSamples16k)
            if retainSamples16k && s.samples16k.capacity < 16_000 * 30 {
                s.samples16k.reserveCapacity(16_000 * 30)
            }
            return s.generation
        }

        let bufferCallback = onAudioBuffer
        let samplesCallback = onSamples16k

        inputNode.installTap(onBus: 0, bufferSize: tapFrames, format: hwFormat) { [weak self] buffer, _ in
            guard let self else { return }
            bufferCallback?(buffer)
            let rms = Self.computeRMS(buffer: buffer)

            // Allocation-free real-time update: store scalar RMS for the UI ticker to poll.
            self.state.withLockUnchecked { s in
                if s.isCapturing && s.generation == generation {
                    s.latestAmplitude = rms
                    if buffer.frameLength > 0 {
                        s.receivedAnyAudio = true
                    }
                }
            }

            if let converter, let outBuffer = reusableOutBuffer {
                Self.convertAndAppendAllFrames(
                    buffer: buffer,
                    outBuffer: outBuffer,
                    converter: converter
                ) { ptr in
                    samplesCallback?(ptr)
                    if retainSamples16k {
                        self.state.withLockUnchecked { s in
                            if s.isCapturing && s.generation == generation {
                                s.samples16k.append(contentsOf: ptr)
                            }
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

    /// Stops capture and returns all accumulated 16 kHz mono PCM samples plus whether any audio arrived.
    func stopAndDrainSamples() -> (samples: [Float], hadAudio: Bool) {
        stopInternal(returnSamples: true)
    }

    /// Stops capture and immediately discards all buffered audio (used on `Esc` cancel).
    func stopAndDiscard() {
        _ = stopInternal(returnSamples: false)
    }

    private func stopInternal(returnSamples: Bool) -> (samples: [Float], hadAudio: Bool) {
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()

        return state.withLock { s in
            let hadAudio = s.receivedAnyAudio || !s.samples16k.isEmpty
            s.isCapturing = false
            s.receivedAnyAudio = false
            s.latestAmplitude = 0.0
            s.generation &+= 1
            if returnSamples {
                let drained = s.samples16k
                s.samples16k = []
                return (drained, hadAudio)
            } else {
                s.samples16k.removeAll(keepingCapacity: false)
                return ([], hadAudio)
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
