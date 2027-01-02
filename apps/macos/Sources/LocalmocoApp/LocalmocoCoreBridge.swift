import CLocalmocoFFI
import Foundation

/// Safe Swift wrapper around the `crates/localmoco-ffi` C-ABI boundary.
enum LocalmocoCore {
    static var version: String {
        guard let ptr = localmoco_core_version() else { return "0.0.0" }
        return String(cString: ptr)
    }

    static var defaultSampleRateHz: UInt32 {
        localmoco_default_sample_rate_hz()
    }

    static func isAppBlocked(_ bundleID: String) -> Bool {
        guard !bundleID.isEmpty else { return false }
        return bundleID.withCString { localmoco_is_app_blocked($0) }
    }

    static func checkModelCompatibility(modelID: String, mode: LanguageModeOption) -> ModelCompatibility {
        var reasonPtr: UnsafeMutablePointer<CChar>?
        let status = modelID.withCString { idPtr in
            localmoco_check_model_compatibility(idPtr, mode.ffiCode, &reasonPtr)
        }
        defer {
            if let reasonPtr {
                localmoco_string_free(reasonPtr)
            }
        }

        let reason = reasonPtr.map { String(cString: $0) } ?? "Incompatible with selected language mode"
        switch status {
        case UInt8(LOCALMOCO_COMPAT_OK):
            return .compatible
        case UInt8(LOCALMOCO_COMPAT_LIMITED):
            return .limited(reason)
        default:
            return .incompatible(reason)
        }
    }

    enum ModelCacheStatus: Equatable, Sendable {
        case builtIn
        case missing
        case installed(sizeBytes: UInt64)
        case corrupted
        case unknown

        var displayLabel: String {
            switch self {
            case .builtIn:
                "Built-in"
            case .missing:
                "Not downloaded"
            case let .installed(sizeBytes):
                "Installed · \(max(1, Int(sizeBytes / 1_048_576))) MB"
            case .corrupted:
                "Checksum mismatch"
            case .unknown:
                "Unavailable"
            }
        }
    }

    static var defaultModelCacheDirectory: String {
        let base = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        return base
            .appendingPathComponent("Localmoco", isDirectory: true)
            .appendingPathComponent("models", isDirectory: true)
            .path
    }

    static func modelCacheStatus(
        modelID: String,
        cacheDir: String = defaultModelCacheDirectory
    ) -> ModelCacheStatus {
        var sizeBytes: UInt64 = 0
        let code = cacheDir.withCString { dirPtr in
            modelID.withCString { idPtr in
                localmoco_model_cache_status(dirPtr, idPtr, &sizeBytes)
            }
        }
        switch code {
        case UInt8(LOCALMOCO_MODEL_BUILTIN):
            return .builtIn
        case UInt8(LOCALMOCO_MODEL_MISSING):
            return .missing
        case UInt8(LOCALMOCO_MODEL_INSTALLED):
            return .installed(sizeBytes: sizeBytes)
        case UInt8(LOCALMOCO_MODEL_CORRUPTED):
            return .corrupted
        default:
            return .unknown
        }
    }

    enum ModelStoreError: LocalizedError, Sendable {
        case checksumMismatch(String)
        case localFailure(String)

        var errorDescription: String? {
            switch self {
            case let .checksumMismatch(message), let .localFailure(message):
                message
            }
        }
    }

    static func installModelFile(
        modelID: String,
        sourceFilePath: String,
        expectedSHA256: String? = nil,
        cacheDir: String = defaultModelCacheDirectory
    ) throws {
        var errorPtr: UnsafeMutablePointer<CChar>?
        let ok = cacheDir.withCString { dirPtr in
            modelID.withCString { idPtr in
                sourceFilePath.withCString { srcPtr in
                    withOptionalCString(expectedSHA256) { shaPtr in
                        localmoco_model_install_file(dirPtr, idPtr, srcPtr, shaPtr, &errorPtr)
                    }
                }
            }
        }
        defer {
            if let errorPtr {
                localmoco_string_free(errorPtr)
            }
        }
        if !ok {
            let msg = errorPtr.map { String(cString: $0) } ?? "Failed to install model \(modelID)"
            if msg.localizedCaseInsensitiveContains("checksum mismatch") {
                throw ModelStoreError.checksumMismatch(msg)
            }
            throw ModelStoreError.localFailure(msg)
        }
    }

    @discardableResult
    static func removeModel(
        modelID: String,
        cacheDir: String = defaultModelCacheDirectory
    ) throws -> Bool {
        var removed = false
        var errorPtr: UnsafeMutablePointer<CChar>?
        let ok = cacheDir.withCString { dirPtr in
            modelID.withCString { idPtr in
                localmoco_model_remove(dirPtr, idPtr, &removed, &errorPtr)
            }
        }
        defer {
            if let errorPtr {
                localmoco_string_free(errorPtr)
            }
        }
        if !ok {
            let msg = errorPtr.map { String(cString: $0) } ?? "Failed to remove model \(modelID)"
            throw ModelStoreError.localFailure(msg)
        }
        return removed
    }

    static func totalModelCacheBytes(cacheDir: String = defaultModelCacheDirectory) throws -> UInt64 {
        var total: UInt64 = 0
        var errorPtr: UnsafeMutablePointer<CChar>?
        let ok = cacheDir.withCString { dirPtr in
            localmoco_model_cache_total_bytes(dirPtr, &total, &errorPtr)
        }
        defer {
            if let errorPtr {
                localmoco_string_free(errorPtr)
            }
        }
        if !ok {
            let msg = errorPtr.map { String(cString: $0) } ?? "Failed to inspect model cache"
            throw ModelStoreError.localFailure(msg)
        }
        return total
    }

    struct CleanupOutput: Sendable {
        let cleanedText: String
        let isCloudBoost: Bool
    }

    static func cleanupText(
        rawText: String,
        confidence: Float,
        context: LocalAppContext,
        vocabularyHints: [String] = [],
        languageMode: LanguageModeOption,
        allowCloudBoost: Bool,
        cloudThreshold: Float
    ) -> CleanupOutput {
        var cleanedPtr: UnsafeMutablePointer<CChar>?
        var route: UInt8 = 0
        let joinedHints: String? = vocabularyHints.isEmpty ? nil : vocabularyHints.joined(separator: "\n")

        let ok = rawText.withCString { rawPtr in
            context.appID.withCString { appIDPtr in
                context.appName.withCString { appNamePtr in
                    withOptionalCString(context.surroundingText) { surroundingPtr in
                        withOptionalCString(context.windowTitle) { windowTitlePtr in
                            withOptionalCString(joinedHints) { hintsPtr in
                                localmoco_cleanup_text_v2(
                                    rawPtr,
                                    confidence,
                                    appIDPtr,
                                    appNamePtr,
                                    surroundingPtr,
                                    windowTitlePtr,
                                    hintsPtr,
                                    languageMode.ffiCode,
                                    allowCloudBoost,
                                    cloudThreshold,
                                    &cleanedPtr,
                                    &route
                                )
                            }
                        }
                    }
                }
            }
        }
        defer {
            if let cleanedPtr {
                localmoco_string_free(cleanedPtr)
            }
        }

        let cleaned = (ok ? cleanedPtr.map { String(cString: $0) } : nil) ?? rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        return CleanupOutput(
            cleanedText: cleaned,
            isCloudBoost: route == UInt8(LOCALMOCO_ROUTE_CLOUD_BOOST)
        )
    }

    enum CleanupPromptFormat: UInt8, Equatable, Sendable {
        case flowScribe = 0
        case spokenly = 1
        case s1Mini = 2
        case plainChat = 3
        case structuredJson = 4
        case gemmaTurn = 5
    }

    struct FormattedCleanupPrompt: Equatable, Sendable {
        let format: CleanupPromptFormat
        let renderedCompletion: String
    }

    static func buildCleanupPrompt(
        modelID: String,
        rawText: String,
        context: LocalAppContext,
        vocabularyHints: [String] = [],
        languageMode: LanguageModeOption
    ) -> FormattedCleanupPrompt? {
        var formatCode: UInt8 = 0
        var promptPtr: UnsafeMutablePointer<CChar>?
        let joinedHints: String? = vocabularyHints.isEmpty ? nil : vocabularyHints.joined(separator: "\n")

        let ok = modelID.withCString { modelPtr in
            rawText.withCString { rawPtr in
                context.appID.withCString { appIDPtr in
                    context.appName.withCString { appNamePtr in
                        withOptionalCString(context.surroundingText) { surroundingPtr in
                            withOptionalCString(context.windowTitle) { windowTitlePtr in
                                withOptionalCString(joinedHints) { hintsPtr in
                                    localmoco_build_cleanup_prompt(
                                        modelPtr,
                                        rawPtr,
                                        appIDPtr,
                                        appNamePtr,
                                        surroundingPtr,
                                        windowTitlePtr,
                                        hintsPtr,
                                        languageMode.ffiCode,
                                        &formatCode,
                                        &promptPtr
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }
        defer {
            if let promptPtr {
                localmoco_string_free(promptPtr)
            }
        }

        guard ok, let promptPtr else { return nil }
        let format = CleanupPromptFormat(rawValue: formatCode) ?? .structuredJson
        return FormattedCleanupPrompt(
            format: format,
            renderedCompletion: String(cString: promptPtr)
        )
    }

    static func sanitizeLLMOutput(_ rawOutput: String) -> String? {
        var cleanedPtr: UnsafeMutablePointer<CChar>?
        let ok = rawOutput.withCString { rawPtr in
            localmoco_sanitize_llm_output(rawPtr, &cleanedPtr)
        }
        defer {
            if let cleanedPtr {
                localmoco_string_free(cleanedPtr)
            }
        }
        guard ok, let cleanedPtr else { return nil }
        return String(cString: cleanedPtr)
    }

    struct CatalogModelMetricsSnapshot: Sendable {
        let activeRamMB: Int
        let typicalLatencyMs: Int
        let metrics: ModelMetrics?
    }

    static func modelMetrics(modelID: String) -> CatalogModelMetricsSnapshot? {
        var activeRamMB: UInt32 = 0
        var typicalLatencyMs: UInt32 = 0
        var qualityScore: UInt8 = 0
        var speedScore: UInt8 = 0
        var sourceCode: UInt8 = UInt8(LOCALMOCO_METRIC_SOURCE_NONE)
        var labelPtr: UnsafeMutablePointer<CChar>?

        let ok = modelID.withCString { idPtr in
            localmoco_model_metrics(
                idPtr,
                &activeRamMB,
                &typicalLatencyMs,
                &qualityScore,
                &speedScore,
                &sourceCode,
                &labelPtr
            )
        }
        defer {
            if let labelPtr {
                localmoco_string_free(labelPtr)
            }
        }

        guard ok else { return nil }

        let metrics: ModelMetrics?
        if sourceCode != UInt8(LOCALMOCO_METRIC_SOURCE_NONE), let labelPtr {
            let source: ModelMetricSource = switch sourceCode {
            case UInt8(LOCALMOCO_METRIC_SOURCE_MEASURED): .measured
            case UInt8(LOCALMOCO_METRIC_SOURCE_REFERENCE): .reference
            default: .baseline
            }
            metrics = ModelMetrics(
                qualityScore: Int(qualityScore),
                speedScore: Int(speedScore),
                qualityLabel: String(cString: labelPtr),
                source: source
            )
        } else {
            metrics = nil
        }

        return CatalogModelMetricsSnapshot(
            activeRamMB: Int(activeRamMB),
            typicalLatencyMs: Int(typicalLatencyMs),
            metrics: metrics
        )
    }

    struct ModelDownloadInfo: Equatable, Sendable {
        let urls: [URL]
        let sha256: String
        let downloadSizeMB: Int
    }

    static func modelDownloadInfo(modelID: String) -> ModelDownloadInfo? {
        var urlsPtr: UnsafeMutablePointer<CChar>?
        var shaPtr: UnsafeMutablePointer<CChar>?
        var sizeMB: UInt32 = 0

        let ok = modelID.withCString { idPtr in
            localmoco_model_download_info(idPtr, &urlsPtr, &shaPtr, &sizeMB)
        }
        defer {
            if let urlsPtr {
                localmoco_string_free(urlsPtr)
            }
            if let shaPtr {
                localmoco_string_free(shaPtr)
            }
        }

        guard ok, let urlsPtr, let shaPtr else { return nil }
        let urls = String(cString: urlsPtr)
            .split(separator: "\n")
            .compactMap { URL(string: String($0)) }
            .filter { $0.scheme?.lowercased() == "https" }
        guard !urls.isEmpty else { return nil }
        return ModelDownloadInfo(
            urls: urls,
            sha256: String(cString: shaPtr),
            downloadSizeMB: Int(sizeMB)
        )
    }

    static func shouldBypassCleanupLLM(
        rawText: String,
        confidence: Float,
        languageMode: LanguageModeOption
    ) -> Bool {
        rawText.withCString { rawPtr in
            localmoco_cleanup_should_bypass_llm(rawPtr, confidence, languageMode.ffiCode)
        }
    }

    static func buildLlamaCompletionRequest(
        modelID: String,
        rawText: String,
        context: LocalAppContext,
        vocabularyHints: [String] = [],
        languageMode: LanguageModeOption,
        maxTokens: UInt32 = 160
    ) -> String? {
        var jsonPtr: UnsafeMutablePointer<CChar>?
        let joinedHints: String? = vocabularyHints.isEmpty ? nil : vocabularyHints.joined(separator: "\n")

        let ok = modelID.withCString { modelPtr in
            rawText.withCString { rawPtr in
                context.appID.withCString { appIDPtr in
                    context.appName.withCString { appNamePtr in
                        withOptionalCString(context.surroundingText) { surroundingPtr in
                            withOptionalCString(context.windowTitle) { windowTitlePtr in
                                withOptionalCString(joinedHints) { hintsPtr in
                                    localmoco_build_llama_completion_request(
                                        modelPtr,
                                        rawPtr,
                                        appIDPtr,
                                        appNamePtr,
                                        surroundingPtr,
                                        windowTitlePtr,
                                        hintsPtr,
                                        languageMode.ffiCode,
                                        maxTokens,
                                        &jsonPtr
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }
        defer {
            if let jsonPtr {
                localmoco_string_free(jsonPtr)
            }
        }

        guard ok, let jsonPtr else { return nil }
        return String(cString: jsonPtr)
    }

    /// Decodes raw SentencePiece token pieces into normalized transcript text via Rust core.
    static func decodeSentencePiecePieces(_ pieces: [String]) -> String {
        guard !pieces.isEmpty else { return "" }
        let cStrings: [UnsafeMutablePointer<CChar>?] = pieces.map { strdup($0) }
        defer {
            for ptr in cStrings where ptr != nil {
                free(ptr)
            }
        }
        let constPtrs: [UnsafePointer<CChar>?] = cStrings.map { $0.map { UnsafePointer($0) } }
        var outPtr: UnsafeMutablePointer<CChar>?
        let ok = constPtrs.withUnsafeBufferPointer { buf in
            localmoco_decode_sentencepiece_pieces(buf.baseAddress, buf.count, &outPtr)
        }
        defer {
            if let outPtr {
                localmoco_string_free(outPtr)
            }
        }
        guard ok, let outPtr else { return "" }
        return String(cString: outPtr)
    }

    /// Stitches overlapping chunk transcripts into one deduplicated string via Rust core.
    static func mergeChunkTranscripts(_ chunks: [String]) -> String {
        guard !chunks.isEmpty else { return "" }
        let cStrings: [UnsafeMutablePointer<CChar>?] = chunks.map { strdup($0) }
        defer {
            for ptr in cStrings where ptr != nil {
                free(ptr)
            }
        }
        let constPtrs: [UnsafePointer<CChar>?] = cStrings.map { $0.map { UnsafePointer($0) } }
        var outPtr: UnsafeMutablePointer<CChar>?
        let ok = constPtrs.withUnsafeBufferPointer { buf in
            localmoco_merge_chunk_transcripts(buf.baseAddress, buf.count, &outPtr)
        }
        defer {
            if let outPtr {
                localmoco_string_free(outPtr)
            }
        }
        guard ok, let outPtr else { return "" }
        return String(cString: outPtr)
    }

    struct BoundedChunkTranscript: Sendable {
        let text: String
        let headOverlapWords: Int
        let tailOverlapWords: Int
    }

    /// Stitches overlapping chunk transcripts while restricting deduplication strictly to words
    /// emitted within each chunk's leading/trailing overlap audio interval.
    static func mergeBoundedChunkTranscripts(_ chunks: [BoundedChunkTranscript]) -> String {
        guard !chunks.isEmpty else { return "" }
        let cStrings: [UnsafeMutablePointer<CChar>?] = chunks.map { strdup($0.text) }
        defer {
            for ptr in cStrings where ptr != nil {
                free(ptr)
            }
        }
        let constPtrs: [UnsafePointer<CChar>?] = cStrings.map { $0.map { UnsafePointer($0) } }
        let heads: [Int] = chunks.map(\.headOverlapWords)
        let tails: [Int] = chunks.map(\.tailOverlapWords)
        var outPtr: UnsafeMutablePointer<CChar>?
        let ok = constPtrs.withUnsafeBufferPointer { textBuf in
            heads.withUnsafeBufferPointer { headBuf in
                tails.withUnsafeBufferPointer { tailBuf in
                    localmoco_merge_bounded_chunk_transcripts(
                        textBuf.baseAddress,
                        headBuf.baseAddress,
                        tailBuf.baseAddress,
                        textBuf.count,
                        &outPtr
                    )
                }
            }
        }
        defer {
            if let outPtr {
                localmoco_string_free(outPtr)
            }
        }
        guard ok, let outPtr else { return "" }
        return String(cString: outPtr)
    }

    /// Returns `true` when `libonnxruntime` is dynamically available for live Stage-0 ONNX models.
    static var isOnnxRuntimeAvailable: Bool {
        localmoco_onnx_runtime_available()
    }
}

/// Thread-safe RAII actor wrapping an opaque Rust `LocalmocoSessionHandle`.
///
/// Running FFI audio ingestion (`pushAudio`) and finalization (`finish`) inside a dedicated
/// Swift `actor` keeps heavy VAD/ASR/cleanup work off `@MainActor` while guaranteeing exclusive
/// access to the Rust handle.
actor LocalmocoCoreSession {
    struct FinishOutput: Sendable {
        let cleanedText: String
        let audioDurationMs: UInt64
        let isCloudBoost: Bool
    }

    // Safe: all accesses occur exclusively inside this actor, and `deinit` runs only after
    // the last reference to the actor is released.
    private nonisolated(unsafe) var handle: OpaquePointer?

    init() {
        self.handle = localmoco_session_new()
    }

    deinit {
        if let handle {
            localmoco_session_free(handle)
        }
    }

    @discardableResult
    func configureFrontend(
        clearVoiceEnabled: Bool,
        neuralVadEnabled: Bool,
        smartTurnEnabled: Bool,
        vadSensitivity: Float,
        silenceTimeoutMs: UInt64,
        cacheDir: String = LocalmocoCore.defaultModelCacheDirectory
    ) -> Bool {
        guard let handle else { return false }
        return cacheDir.withCString { cachePtr in
            localmoco_session_configure_frontend_v2(
                handle,
                cachePtr,
                clearVoiceEnabled,
                neuralVadEnabled,
                smartTurnEnabled,
                vadSensitivity,
                silenceTimeoutMs
            )
        }
    }

    @discardableResult
    func start(context: LocalAppContext, languageMode: LanguageModeOption) -> Bool {
        guard !Task.isCancelled, let handle else { return false }
        return context.appID.withCString { appIDPtr in
            context.appName.withCString { appNamePtr in
                withOptionalCString(context.surroundingText) { surroundingPtr in
                    localmoco_session_start(
                        handle,
                        appIDPtr,
                        appNamePtr,
                        surroundingPtr,
                        languageMode.ffiCode
                    )
                }
            }
        }
    }

    @discardableResult
    func startHandsFree(context: LocalAppContext, languageMode: LanguageModeOption) -> Bool {
        guard !Task.isCancelled, let handle else { return false }
        return context.appID.withCString { appIDPtr in
            context.appName.withCString { appNamePtr in
                withOptionalCString(context.surroundingText) { surroundingPtr in
                    localmoco_session_start_hands_free(
                        handle,
                        appIDPtr,
                        appNamePtr,
                        surroundingPtr,
                        languageMode.ffiCode
                    )
                }
            }
        }
    }

    struct TurnAudioStatus: Sendable {
        let ok: Bool
        let turnComplete: Bool
        let completionProbability: Float
        let consumedSamples: Int
    }

    @discardableResult
    func pushAudio(_ samples: [Float]) -> Bool {
        guard let handle else { return false }
        return samples.withUnsafeBufferPointer { buf in
            localmoco_session_push_audio(handle, buf.baseAddress, buf.count)
        }
    }

    func pushAudioWithTurn(_ samples: [Float]) -> TurnAudioStatus {
        guard let handle else {
            return TurnAudioStatus(
                ok: false,
                turnComplete: false,
                completionProbability: 0,
                consumedSamples: 0
            )
        }
        var turnComplete = false
        var probability: Float = 0
        var consumedSamples: Int = 0
        let ok = samples.withUnsafeBufferPointer { buf in
            localmoco_session_push_audio_with_turn(
                handle,
                buf.baseAddress,
                buf.count,
                &turnComplete,
                &probability,
                &consumedSamples
            )
        }
        return TurnAudioStatus(
            ok: ok,
            turnComplete: turnComplete,
            completionProbability: probability,
            consumedSamples: consumedSamples
        )
    }

    func finish() -> FinishOutput? {
        guard let handle else { return nil }
        var cleanedPtr: UnsafeMutablePointer<CChar>?
        var audioMs: UInt64 = 0
        var route: UInt8 = 0

        let ok = localmoco_session_finish(handle, &cleanedPtr, &audioMs, &route)
        defer {
            if let cleanedPtr {
                localmoco_string_free(cleanedPtr)
            }
        }

        guard ok else { return nil }
        let text = cleanedPtr.map { String(cString: $0) } ?? ""
        return FinishOutput(
            cleanedText: text,
            audioDurationMs: audioMs,
            isCloudBoost: route == UInt8(LOCALMOCO_ROUTE_CLOUD_BOOST)
        )
    }

    func cancel() {
        guard let handle else { return }
        localmoco_session_cancel(handle)
    }

    @discardableResult
    func unloadIdle() -> Bool {
        guard let handle else { return false }
        return localmoco_session_unload_idle(handle)
    }
}

private func withOptionalCString<Result>(
    _ string: String?,
    _ body: (UnsafePointer<CChar>?) -> Result
) -> Result {
    if let string {
        return string.withCString { body($0) }
    }
    return body(nil)
}

private extension LanguageModeOption {
    var ffiCode: UInt8 {
        switch self {
        case .english: UInt8(LOCALMOCO_LANG_ENGLISH)
        case .autoDetect: UInt8(LOCALMOCO_LANG_AUTO_DETECT)
        case .codeSwitchZhEn: UInt8(LOCALMOCO_LANG_CODESWITCH_ZH_EN)
        }
    }
}
