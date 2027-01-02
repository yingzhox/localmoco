import CoreML
import Foundation

/// On-device CoreML runner for `parakeet-redux-coreml` (Parakeet-TDT 0.6B v3).
///
/// Uses Apple's native `CoreML` framework with `.cpuAndGPU` compute units (verified `287 MB`
/// `phys_footprint` and `~71 ms` warm p50 on Apple Silicon — avoiding macOS 26 ANE compile
/// stalls) and zero third-party runtime dependencies.
///
/// Security & lifecycle invariants:
/// - Verifies `<cache_dir>/parakeet-redux-coreml/model.bin` against its pinned catalog SHA-256
///   on cold start (and uses an O(1) `stat()` fingerprint on warm hits).
/// - Validates every archive entry via `tar -tvzf` (rejecting symlinks, hardlinks, device nodes,
///   absolute paths, and `..` traversal) before unpacking into a staging directory and atomically
///   promoting into `unpacked/`.
/// - Releases all 4 `MLModel` instances on `unload()` so idle RAM returns below 40 MB.
actor LocalParakeetCoreMLRunner {
    static let modelID = "parakeet-redux-coreml"
    /// Parakeet-Redux's ternary LUT2 encoder requires CoreML ops introduced in macOS 15.
    nonisolated static let isSupportedOS: Bool = {
        if #available(macOS 15.0, *) {
            return true
        }
        return false
    }()

    private static let windowSamples = 240_000 // 15.0 s @ 16 kHz
    private static let chunkOverlapSamples = 24_000 // 1.5 s overlap for >15 s audio
    private static let encoderFrameStrideSamples = 1_280 // 80 ms per encoder frame (8x @ 10 ms hop)
    private static let overlapAlignmentMarginSamples = 3_840 // 240 ms TDT emission jitter margin
    private static let encoderHiddenDim = 1024
    private static let decoderLayers = 2
    private static let decoderHiddenDim = 640
    private static let maxSymbolsPerStep = 10
    private static let verifiedStampFilename = ".verified-sha256"

    struct TranscriptionOutput: Sendable {
        let text: String
        let confidence: Float
    }

    private struct FileFingerprint: Equatable, Sendable {
        let size: UInt64
        let modifiedTime: Date
    }

    private final class LoadedPipeline: @unchecked Sendable {
        let archivePath: String
        let fingerprint: FileFingerprint
        let preprocessor: MLModel
        let encoder: MLModel
        let decoder: MLModel
        let joint: MLModel
        let vocab: [Int: String]
        let blankID: Int32

        init(
            archivePath: String,
            fingerprint: FileFingerprint,
            preprocessor: MLModel,
            encoder: MLModel,
            decoder: MLModel,
            joint: MLModel,
            vocab: [Int: String],
            blankID: Int32
        ) {
            self.archivePath = archivePath
            self.fingerprint = fingerprint
            self.preprocessor = preprocessor
            self.encoder = encoder
            self.decoder = decoder
            self.joint = joint
            self.vocab = vocab
            self.blankID = blankID
        }
    }

    private struct PendingLoad {
        let attemptID: UUID
        let archivePath: String
        let task: Task<LoadedPipeline?, Never>
    }

    private var loaded: LoadedPipeline?
    private var pendingLoad: PendingLoad?

    /// Returns `true` when this macOS version supports Parakeet-Redux CoreML (macOS 15+) and
    /// the verified archive is present on disk (O(1) `stat()` check so push-to-talk start never
    /// blocks on SHA-256 hashing).
    nonisolated static func isInstalledOnDisk(
        cacheDir: String = LocalmocoCore.defaultModelCacheDirectory
    ) -> Bool {
        guard Self.isSupportedOS else { return false }
        let archivePath = Self.archiveURL(cacheDir: cacheDir).path
        var isDir: ObjCBool = false
        return FileManager.default.fileExists(atPath: archivePath, isDirectory: &isDir) && !isDir.boolValue
    }

    /// Transcribes a 16 kHz mono float32 audio buffer using the locally cached
    /// `parakeet-redux-coreml` CoreML bundle, returning `nil` if unsupported, missing,
    /// corrupted, cancelled, or inference fails so callers can fall back cleanly.
    ///
    /// Executes actor-isolated in the caller's structured task so:
    /// 1. Synchronous `MLModel.prediction` calls on shared models are strictly serialized.
    /// 2. Session cancellation (`sessionTask.cancel()`) propagates immediately into every
    ///    `Task.isCancelled` check inside the decoder loop.
    func transcribe(
        samples16k: [Float],
        cacheDir: String = LocalmocoCore.defaultModelCacheDirectory
    ) async -> TranscriptionOutput? {
        guard Self.isSupportedOS, !samples16k.isEmpty, !Task.isCancelled else { return nil }
        guard let pipeline = await ensureLoaded(cacheDir: cacheDir) else { return nil }
        guard !Task.isCancelled else { return nil }

        let output = Self.runInference(pipeline: pipeline, samples: samples16k)
        guard !Task.isCancelled else { return nil }
        return output
    }

    /// Releases all loaded CoreML models and cancels any in-flight cold load.
    func unload() {
        pendingLoad?.task.cancel()
        pendingLoad = nil
        loaded = nil
    }

    // MARK: - Loading & Safe Unpacking

    private func ensureLoaded(cacheDir: String) async -> LoadedPipeline? {
        let archiveURL = Self.archiveURL(cacheDir: cacheDir)
        let archivePath = archiveURL.path

        if let current = loaded,
           current.archivePath == archivePath,
           let liveFP = Self.fileFingerprint(atPath: archivePath),
           liveFP == current.fingerprint
        {
            return current
        }

        if let pending = pendingLoad, pending.archivePath == archivePath {
            return await pending.task.value
        }

        if let previous = pendingLoad {
            previous.task.cancel()
            pendingLoad = nil
        }
        loaded = nil

        let attemptID = UUID()
        let task = Task<LoadedPipeline?, Never> { [weak self] in
            let result = await Task.detached(priority: .userInitiated) {
                Self.verifyUnpackAndLoad(cacheDir: cacheDir)
            }.value
            await self?.publishLoadResult(attemptID: attemptID, pipeline: result)
            return result
        }
        pendingLoad = PendingLoad(attemptID: attemptID, archivePath: archivePath, task: task)
        return await task.value
    }

    private func publishLoadResult(attemptID: UUID, pipeline: LoadedPipeline?) {
        guard pendingLoad?.attemptID == attemptID else { return }
        pendingLoad = nil
        if let pipeline {
            loaded = pipeline
        }
    }

    private nonisolated static func archiveURL(cacheDir: String) -> URL {
        URL(fileURLWithPath: cacheDir, isDirectory: true)
            .appendingPathComponent(Self.modelID, isDirectory: true)
            .appendingPathComponent("model.bin", isDirectory: false)
    }

    private nonisolated static func fileFingerprint(atPath path: String) -> FileFingerprint? {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: path),
              let size = attrs[.size] as? NSNumber,
              let modified = attrs[.modificationDate] as? Date
        else {
            return nil
        }
        return FileFingerprint(size: size.uint64Value, modifiedTime: modified)
    }

    private nonisolated static func verifyUnpackAndLoad(cacheDir: String) -> LoadedPipeline? {
        guard Self.isSupportedOS, !Task.isCancelled else { return nil }
        guard case .installed = LocalmocoCore.modelCacheStatus(modelID: Self.modelID, cacheDir: cacheDir) else {
            return nil
        }
        guard let expectedSHA = LocalmocoCore.modelDownloadInfo(modelID: Self.modelID)?.sha256 else {
            return nil
        }
        let archiveURL = Self.archiveURL(cacheDir: cacheDir)
        guard let fingerprint = Self.fileFingerprint(atPath: archiveURL.path) else {
            return nil
        }

        // First try reusing a valid extracted tree; if loading vocabulary or any CoreML model
        // fails (e.g. partial/damaged file inside `unpacked/`), invalidate and re-extract once
        // from the SHA-256 verified archive.
        guard let firstBundle = Self.ensureUnpackedBundle(
            archiveURL: archiveURL,
            expectedSHA256: expectedSHA,
            forceReextract: false
        ) else {
            return nil
        }
        guard !Task.isCancelled else { return nil }

        if let pipeline = Self.loadPipeline(
            from: firstBundle.directory,
            archivePath: archiveURL.path,
            fingerprint: fingerprint
        ) {
            return pipeline
        }

        guard firstBundle.wasReused, !Task.isCancelled else {
            return nil
        }

        guard let rebuiltBundle = Self.ensureUnpackedBundle(
            archiveURL: archiveURL,
            expectedSHA256: expectedSHA,
            forceReextract: true
        ) else {
            return nil
        }
        guard !Task.isCancelled else { return nil }

        return Self.loadPipeline(
            from: rebuiltBundle.directory,
            archivePath: archiveURL.path,
            fingerprint: fingerprint
        )
    }

    private nonisolated static func loadPipeline(
        from modelDir: URL,
        archivePath: String,
        fingerprint: FileFingerprint
    ) -> LoadedPipeline? {
        guard let vocab = Self.loadVocabulary(from: modelDir), !vocab.isEmpty else {
            return nil
        }
        let blankID = Int32((vocab.keys.max() ?? 8191) + 1)

        let config = MLModelConfiguration()
        // `.cpuAndGPU` avoids macOS 26 ANE compilation stalls (1.2 s vs 161 s) and cuts
        // active `phys_footprint` from 874 MB down to ~287 MB.
        config.computeUnits = .cpuAndGPU

        do {
            let preprocessor = try MLModel(
                contentsOf: modelDir.appendingPathComponent("Preprocessor.mlmodelc", isDirectory: true),
                configuration: config
            )
            let encoder = try MLModel(
                contentsOf: modelDir.appendingPathComponent("Encoder.mlmodelc", isDirectory: true),
                configuration: config
            )
            let decoder = try MLModel(
                contentsOf: modelDir.appendingPathComponent("Decoder.mlmodelc", isDirectory: true),
                configuration: config
            )
            let joint = try MLModel(
                contentsOf: modelDir.appendingPathComponent("JointDecisionv3.mlmodelc", isDirectory: true),
                configuration: config
            )
            return LoadedPipeline(
                archivePath: archivePath,
                fingerprint: fingerprint,
                preprocessor: preprocessor,
                encoder: encoder,
                decoder: decoder,
                joint: joint,
                vocab: vocab,
                blankID: blankID
            )
        } catch {
            return nil
        }
    }

    private nonisolated static func ensureUnpackedBundle(
        archiveURL: URL,
        expectedSHA256: String,
        forceReextract: Bool
    ) -> (directory: URL, wasReused: Bool)? {
        let modelRoot = archiveURL.deletingLastPathComponent()
        let unpackedDir = modelRoot.appendingPathComponent("unpacked", isDirectory: true)
        let stampURL = unpackedDir.appendingPathComponent(Self.verifiedStampFilename, isDirectory: false)

        if !forceReextract,
           let existingStamp = try? String(contentsOf: stampURL, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines),
           existingStamp == expectedSHA256,
           Self.hasRequiredArtifacts(in: unpackedDir)
        {
            return (unpackedDir, true)
        }

        // Validate every tar entry before extracting to prevent Zip-Slip / symlink escapes.
        guard Self.validateTarArchiveEntries(archiveURL: archiveURL) else {
            return nil
        }

        let stagingDir = modelRoot.appendingPathComponent(
            "unpacked.part.\(UUID().uuidString)",
            isDirectory: true
        )
        let fm = FileManager.default
        defer {
            try? fm.removeItem(at: stagingDir)
        }

        do {
            try fm.createDirectory(
                at: stagingDir,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
        } catch {
            return nil
        }

        guard Self.runTar(
            arguments: [
                "-xzf", archiveURL.path,
                "-C", stagingDir.path,
                "--no-same-owner",
                "--no-same-permissions",
            ],
            captureStdout: false
        ) != nil else {
            return nil
        }

        guard let payloadDir = Self.locateArtifactDirectory(in: stagingDir) else {
            return nil
        }

        do {
            try expectedSHA256.write(
                to: payloadDir.appendingPathComponent(Self.verifiedStampFilename, isDirectory: false),
                atomically: true,
                encoding: .utf8
            )
            if fm.fileExists(atPath: unpackedDir.path) {
                try fm.removeItem(at: unpackedDir)
            }
            try fm.moveItem(at: payloadDir, to: unpackedDir)
            return (unpackedDir, false)
        } catch {
            return nil
        }
    }

    private nonisolated static func validateTarArchiveEntries(archiveURL: URL) -> Bool {
        guard let verboseListing = Self.runTar(arguments: ["-tvzf", archiveURL.path], captureStdout: true),
              let pathListing = Self.runTar(arguments: ["-tzf", archiveURL.path], captureStdout: true)
        else {
            return false
        }
        var typeCount = 0
        for rawLine in verboseListing.split(whereSeparator: \.isNewline) {
            guard let modeChar = rawLine.first else { continue }
            // Allow only regular files ('-') and directories ('d'). Reject symlinks ('l'),
            // hardlinks ('h'), devices ('b'/'c'), fifos ('p'), etc.
            guard modeChar == "-" || modeChar == "d" else {
                return false
            }
            typeCount += 1
        }
        var pathCount = 0
        for rawPath in pathListing.split(whereSeparator: \.isNewline) {
            let entryPath = String(rawPath)
            if entryPath.isEmpty || entryPath.hasPrefix("/") {
                return false
            }
            let components = entryPath.split(separator: "/")
            if components.contains("..") {
                return false
            }
            pathCount += 1
        }
        return typeCount > 0 && typeCount == pathCount
    }

    private nonisolated static func runTar(arguments: [String], captureStdout: Bool) -> String? {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/tar")
        process.arguments = arguments
        process.standardError = FileHandle.nullDevice
        let stdoutPipe: Pipe?
        if captureStdout {
            let pipe = Pipe()
            process.standardOutput = pipe
            stdoutPipe = pipe
        } else {
            process.standardOutput = FileHandle.nullDevice
            stdoutPipe = nil
        }
        do {
            try process.run()
        } catch {
            return nil
        }
        let data = stdoutPipe?.fileHandleForReading.readDataToEndOfFile() ?? Data()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else { return nil }
        return String(data: data, encoding: .utf8) ?? ""
    }

    private nonisolated static func locateArtifactDirectory(in root: URL) -> URL? {
        if Self.hasRequiredArtifacts(in: root) {
            return root
        }
        guard let children = try? FileManager.default.contentsOfDirectory(
            at: root,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else {
            return nil
        }
        for child in children {
            if Self.hasRequiredArtifacts(in: child) {
                return child
            }
        }
        return nil
    }

    private nonisolated static func hasRequiredArtifacts(in directory: URL) -> Bool {
        let fm = FileManager.default
        let requiredModels = [
            "Preprocessor.mlmodelc",
            "Encoder.mlmodelc",
            "Decoder.mlmodelc",
            "JointDecisionv3.mlmodelc",
        ]
        for name in requiredModels {
            var isDir: ObjCBool = false
            let path = directory.appendingPathComponent(name, isDirectory: true).path
            if !fm.fileExists(atPath: path, isDirectory: &isDir) || !isDir.boolValue {
                return false
            }
        }
        let hasV3Vocab = fm.fileExists(
            atPath: directory.appendingPathComponent("parakeet_v3_vocab.json").path
        )
        let hasFallbackVocab = fm.fileExists(
            atPath: directory.appendingPathComponent("parakeet_vocab.json").path
        )
        return hasV3Vocab || hasFallbackVocab
    }

    private nonisolated static func loadVocabulary(from directory: URL) -> [Int: String]? {
        let v3URL = directory.appendingPathComponent("parakeet_v3_vocab.json")
        let fallbackURL = directory.appendingPathComponent("parakeet_vocab.json")
        let targetURL = FileManager.default.fileExists(atPath: v3URL.path) ? v3URL : fallbackURL
        guard let data = try? Data(contentsOf: targetURL),
              let raw = try? JSONDecoder().decode([String: String].self, from: data)
        else {
            return nil
        }
        var map = [Int: String](minimumCapacity: raw.count)
        for (key, value) in raw {
            if let idx = Int(key) {
                map[idx] = value
            }
        }
        return map
    }

    // MARK: - CoreML TDT Greedy Decoding

    private nonisolated static func runInference(
        pipeline: LoadedPipeline,
        samples: [Float]
    ) -> TranscriptionOutput? {
        let ranges = Self.planChunks(sampleCount: samples.count)
        guard !ranges.isEmpty else { return nil }

        var boundedChunks: [LocalmocoCore.BoundedChunkTranscript] = []
        var probSum: Double = 0
        var probCount: Int = 0

        for (index, range) in ranges.enumerated() {
            guard !Task.isCancelled else { return nil }
            let slice = Array(samples[range])
            let leadingOverlapSamples = index > 0
                ? max(0, ranges[index - 1].upperBound - range.lowerBound)
                : 0
            let trailingOverlapSamples = index + 1 < ranges.count
                ? max(0, range.upperBound - ranges[index + 1].lowerBound)
                : 0
            guard let decoded = Self.decodeWindow(
                pipeline: pipeline,
                samples: slice,
                leadingOverlapSamples: leadingOverlapSamples,
                trailingOverlapSamples: trailingOverlapSamples
            ) else {
                return nil
            }
            // Always append every window (including empty ones) so Rust's bounded merger resets
            // overlap across silent middle windows and never merges non-adjacent chunks.
            boundedChunks.append(
                LocalmocoCore.BoundedChunkTranscript(
                    text: decoded.text,
                    headOverlapWords: decoded.text.isEmpty ? 0 : decoded.headOverlapWords,
                    tailOverlapWords: decoded.text.isEmpty ? 0 : decoded.tailOverlapWords
                )
            )
            probSum += decoded.probSum
            probCount += decoded.probCount
        }

        let merged: String
        if boundedChunks.count <= 1 {
            merged = boundedChunks.first?.text ?? ""
        } else {
            merged = LocalmocoCore.mergeBoundedChunkTranscripts(boundedChunks)
        }
        guard !merged.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return nil
        }

        let avgConfidence: Float
        if probCount > 0 {
            avgConfidence = Float(min(max(probSum / Double(probCount), 0.0), 1.0))
        } else {
            avgConfidence = 0.90
        }
        return TranscriptionOutput(text: merged, confidence: avgConfidence)
    }

    private nonisolated static func planChunks(sampleCount: Int) -> [Range<Int>] {
        guard sampleCount > 0 else { return [] }
        if sampleCount <= Self.windowSamples {
            return [0 ..< sampleCount]
        }
        let step = Self.windowSamples - Self.chunkOverlapSamples
        var ranges: [Range<Int>] = []
        var start = 0
        while start < sampleCount {
            let end = min(start + Self.windowSamples, sampleCount)
            ranges.append(start ..< end)
            if end == sampleCount {
                break
            }
            start += step
        }
        return ranges
    }

    private nonisolated static func decodeWindow(
        pipeline: LoadedPipeline,
        samples: [Float],
        leadingOverlapSamples: Int,
        trailingOverlapSamples: Int
    ) -> (text: String, headOverlapWords: Int, tailOverlapWords: Int, probSum: Double, probCount: Int)? {
        do {
            let audioSignal = try MLMultiArray(
                shape: [1, NSNumber(value: Self.windowSamples)],
                dataType: .float32
            )
            let audioPtr = audioSignal.dataPointer.assumingMemoryBound(to: Float.self)
            let audioStride = audioSignal.strides[1].intValue
            let copyCount = min(samples.count, Self.windowSamples)
            if audioStride == 1 {
                audioPtr.initialize(repeating: 0, count: Self.windowSamples)
                samples.withUnsafeBufferPointer { buf in
                    if let base = buf.baseAddress {
                        audioPtr.update(from: base, count: copyCount)
                    }
                }
            } else {
                for i in 0 ..< Self.windowSamples {
                    audioPtr[i * audioStride] = i < copyCount ? samples[i] : 0
                }
            }

            let audioLength = try MLMultiArray(shape: [1], dataType: .int32)
            audioLength.dataPointer.assumingMemoryBound(to: Int32.self)[0] = Int32(copyCount)

            let preOut = try pipeline.preprocessor.prediction(
                from: MLDictionaryFeatureProvider(dictionary: [
                    "audio_signal": audioSignal,
                    "audio_length": audioLength,
                ])
            )
            guard let mel = preOut.featureValue(for: "mel")?.multiArrayValue,
                  let melLength = preOut.featureValue(for: "mel_length")?.multiArrayValue
            else {
                return nil
            }
            guard !Task.isCancelled else { return nil }

            let encOut = try pipeline.encoder.prediction(
                from: MLDictionaryFeatureProvider(dictionary: [
                    "mel": mel,
                    "mel_length": melLength,
                ])
            )
            guard let encTensor = encOut.featureValue(for: "encoder")?.multiArrayValue,
                  let encLengthArr = encOut.featureValue(for: "encoder_length")?.multiArrayValue
            else {
                return nil
            }
            let encLen = Int(encLengthArr.dataPointer.assumingMemoryBound(to: Int32.self)[0])
            guard encLen > 0 else { return ("", 0, 0, 0, 0) }

            var hState = try MLMultiArray(
                shape: [
                    NSNumber(value: Self.decoderLayers),
                    1,
                    NSNumber(value: Self.decoderHiddenDim),
                ],
                dataType: .float32
            )
            var cState = try MLMultiArray(
                shape: [
                    NSNumber(value: Self.decoderLayers),
                    1,
                    NSNumber(value: Self.decoderHiddenDim),
                ],
                dataType: .float32
            )
            hState.dataPointer.assumingMemoryBound(to: Float.self)
                .initialize(repeating: 0, count: hState.count)
            cState.dataPointer.assumingMemoryBound(to: Float.self)
                .initialize(repeating: 0, count: cState.count)

            let targets = try MLMultiArray(shape: [1, 1], dataType: .int32)
            let targetLength = try MLMultiArray(shape: [1], dataType: .int32)
            targetLength.dataPointer.assumingMemoryBound(to: Int32.self)[0] = 1
            targets.dataPointer.assumingMemoryBound(to: Int32.self)[0] = pipeline.blankID

            var decOut = try pipeline.decoder.prediction(
                from: MLDictionaryFeatureProvider(dictionary: [
                    "targets": targets,
                    "target_length": targetLength,
                    "h_in": hState,
                    "c_in": cState,
                ])
            )
            guard var decStep = decOut.featureValue(for: "decoder")?.multiArrayValue,
                  var nextH = decOut.featureValue(for: "h_out")?.multiArrayValue,
                  var nextC = decOut.featureValue(for: "c_out")?.multiArrayValue
            else {
                return nil
            }

            let encStep = try MLMultiArray(
                shape: [1, NSNumber(value: Self.encoderHiddenDim), 1],
                dataType: .float32
            )
            let encStepPtr = encStep.dataPointer.assumingMemoryBound(to: Float.self)
            let encStepStride = encStep.strides[1].intValue
            let encPtr = encTensor.dataPointer.assumingMemoryBound(to: Float.self)
            let encStride1 = encTensor.strides[1].intValue
            let encStride2 = encTensor.strides[2].intValue

            var pieces: [String] = []
            var pieceFrames: [Int] = []
            var probSum: Double = 0
            var probCount = 0
            var t = 0

            while t < encLen {
                guard !Task.isCancelled else { return nil }
                for d in 0 ..< Self.encoderHiddenDim {
                    encStepPtr[d * encStepStride] = encPtr[d * encStride1 + t * encStride2]
                }

                var symbols = 0
                var advanced = false
                while symbols < Self.maxSymbolsPerStep {
                    let jOut = try pipeline.joint.prediction(
                        from: MLDictionaryFeatureProvider(dictionary: [
                            "encoder_step": encStep,
                            "decoder_step": decStep,
                        ])
                    )
                    guard let tokArr = jOut.featureValue(for: "token_id")?.multiArrayValue,
                          let durArr = jOut.featureValue(for: "duration")?.multiArrayValue
                    else {
                        return nil
                    }
                    let tok = tokArr.dataPointer.assumingMemoryBound(to: Int32.self)[0]
                    let dur = Int(durArr.dataPointer.assumingMemoryBound(to: Int32.self)[0])

                    if tok == pipeline.blankID {
                        t += max(1, dur)
                        advanced = true
                        break
                    }

                    if let piece = pipeline.vocab[Int(tok)] {
                        pieces.append(piece)
                        pieceFrames.append(t)
                    }
                    if let probArr = jOut.featureValue(for: "token_prob")?.multiArrayValue {
                        let prob = Double(probArr.dataPointer.assumingMemoryBound(to: Float.self)[0])
                        if prob.isFinite {
                            probSum += prob
                            probCount += 1
                        }
                    }

                    hState = nextH
                    cState = nextC
                    targets.dataPointer.assumingMemoryBound(to: Int32.self)[0] = tok
                    decOut = try pipeline.decoder.prediction(
                        from: MLDictionaryFeatureProvider(dictionary: [
                            "targets": targets,
                            "target_length": targetLength,
                            "h_in": hState,
                            "c_in": cState,
                        ])
                    )
                    guard let updatedDec = decOut.featureValue(for: "decoder")?.multiArrayValue,
                          let updatedH = decOut.featureValue(for: "h_out")?.multiArrayValue,
                          let updatedC = decOut.featureValue(for: "c_out")?.multiArrayValue
                    else {
                        return nil
                    }
                    decStep = updatedDec
                    nextH = updatedH
                    nextC = updatedC
                    symbols += 1

                    if dur > 0 {
                        t += dur
                        advanced = true
                        break
                    }
                }
                if !advanced {
                    t += 1
                }
            }

            let text = LocalmocoCore.decodeSentencePiecePieces(pieces)
            let headCutoffSamples = leadingOverlapSamples > 0
                ? leadingOverlapSamples + Self.overlapAlignmentMarginSamples
                : -1
            let tailStartSamples = trailingOverlapSamples > 0
                ? max(0, copyCount - trailingOverlapSamples - Self.overlapAlignmentMarginSamples)
                : Int.max

            var headPieces: [String] = []
            var tailPieces: [String] = []
            for (idx, piece) in pieces.enumerated() {
                let samplePos = pieceFrames[idx] * Self.encoderFrameStrideSamples
                if headCutoffSamples >= 0 && samplePos <= headCutoffSamples {
                    headPieces.append(piece)
                }
                if samplePos >= tailStartSamples {
                    tailPieces.append(piece)
                }
            }
            let headOverlapWords = headPieces.isEmpty
                ? 0
                : LocalmocoCore.decodeSentencePiecePieces(headPieces)
                    .split(whereSeparator: \.isWhitespace)
                    .count
            let tailOverlapWords = tailPieces.isEmpty
                ? 0
                : LocalmocoCore.decodeSentencePiecePieces(tailPieces)
                    .split(whereSeparator: \.isWhitespace)
                    .count

            return (text, headOverlapWords, tailOverlapWords, probSum, probCount)
        } catch {
            return nil
        }
    }
}
