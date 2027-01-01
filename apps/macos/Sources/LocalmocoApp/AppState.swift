import Foundation
import Observation

/// Visual states for the non-activating floating dictation HUD.
/// Mirrors `SessionState` and `PrivacyPolicy` from `crates/localmoco-core`.
enum DictationHUDState: Equatable, Sendable {
    case idle
    case listening(elapsedSeconds: Double, appName: String)
    case streaming(partialText: String, appName: String)
    case finalizing
    case captured(appName: String, latencyMs: Int)
    case inserted(appName: String, latencyMs: Int)
    case privacyLocked(appName: String)
}

enum SettingsTab: String, CaseIterable, Identifiable, Sendable {
    case general = "General"
    case audio = "Voice & Audio"
    case models = "Models"
    case context = "Context & Style"
    case privacy = "Privacy"
    case history = "History"

    var id: String { rawValue }
}

enum HUDPlacementOption: String, CaseIterable, Identifiable, Sendable {
    case bottomCenter = "Bottom Center"
    case topNotch = "Top Notch"
    case nearCursor = "Near Cursor"

    var id: String { rawValue }
}

enum LanguageModeOption: String, CaseIterable, Identifiable, Sendable {
    case english = "English"
    case autoDetect = "Auto-detect (Multilingual)"
    case codeSwitchZhEn = "Code-Switching (EN + 中文)"

    var id: String { rawValue }

    /// Whether a live on-device ASR backend currently supports this language mode.
    var isLiveBackendAvailable: Bool {
        self == .english
    }
}

enum ModelLanguageTag: String, Sendable {
    case englishOnly = "English only"
    case euMultilingual = "25 EU langs"
    case multilingual = "Multilingual"
    case codeSwitching = "Multilingual · Code-switch"
    case languageAgnostic = "Language-agnostic"
}

/// Three-way compatibility verdict matching `CompatibilityStatus` in `crates/localmoco-core/src/models.rs`.
enum ModelCompatibility: Equatable, Sendable {
    case compatible
    case limited(String)
    case incompatible(String)
}

/// Provenance of a model's benchmark metrics (mirrors `MetricSource` in `crates/localmoco-core/src/models.rs`).
enum ModelMetricSource: String, Sendable {
    case measured = "Measured"
    case reference = "Ref"
    case baseline = "Baseline"
}

/// Concise quality & speed metrics for at-a-glance model selection (mirrors `ModelMetrics`).
struct ModelMetrics: Sendable {
    let qualityScore: Int
    let speedScore: Int
    let qualityLabel: String
    let source: ModelMetricSource
}

struct ModelOption: Identifiable, Sendable {
    let id: String
    let name: String
    let languageTag: ModelLanguageTag
    let paramLabel: String
    let sizeLabel: String
    let ramMB: Int
    let ramLabel: String
    let runtimeLabel: String
    let latencyLabel: String
    let licenseLabel: String
    let metrics: ModelMetrics?

    var summaryLine: String {
        "\(paramLabel) · \(sizeLabel) dl · \(runtimeLabel) · \(licenseLabel)"
    }

    var ramScore: Int {
        switch ramMB {
        case 0: 5
        case 1 ..< 250: 4
        case 250 ..< 500: 3
        case 500 ..< 1000: 2
        default: 1
        }
    }

    var meetsRamTarget: Bool {
        ramMB < 500
    }

    /// Delegates language compatibility evaluation directly to `crates/localmoco-core` via `localmoco-ffi`.
    func compatibility(with mode: LanguageModeOption) -> ModelCompatibility {
        LocalmocoCore.checkModelCompatibility(modelID: id, mode: mode)
    }
}

struct BlockedAppItem: Identifiable, Sendable {
    let id: String
    let name: String
}

struct TranscriptHistoryItem: Identifiable, Codable, Sendable {
    let id: UUID
    let appName: String
    let timestamp: Date
    let latencyMs: Int
    let rawText: String
    let cleanedText: String
}

/// Shared UI state for the menu bar, floating HUD, and Zen Settings window.
/// Privacy blocklist checks and model language compatibility delegate directly to
/// `crates/localmoco-core` via `LocalmocoCore`; catalog display metadata stays mirrored
/// until UniFFI manifest export lands.
@MainActor
@Observable
final class LocalmocoAppState {
    @ObservationIgnored private let store: LocalmocoStore
    @ObservationIgnored private var isHydrating: Bool = false

    // Visual theme & HUD
    var finish: SteelFinish = .brushedSteel { didSet { persistIfReady() } }
    var selectedSettingsTab: SettingsTab = .general
    var hudState: DictationHUDState = .idle
    var isHUDVisible: Bool = false
    var isHotkeyActive: Bool = false
    var speechAnalyzerAvailable: Bool = false
    var liveAmplitude: Double = 0.0

    // General
    var pushToTalkLabel: String = "Right ⌘"
    var handsFreeLabel: String = "2× Right ⌘"
    var hudPlacement: HUDPlacementOption = .bottomCenter { didSet { persistIfReady() } }
    var showLiveWordsInHUD: Bool = true { didSet { persistIfReady() } }
    var soundCuesEnabled: Bool = true { didSet { persistIfReady() } }
    var launchAtLogin: Bool = true { didSet { persistIfReady() } }

    // Voice & Audio (Stage-0 Audio Frontend defaults)
    var selectedMicrophone: String = "System Default Microphone"
    var availableMicrophones: [String] = [
        "System Default Microphone",
    ]
    var languageMode: LanguageModeOption = .english
    var clearVoiceEnabled: Bool = false { didSet { persistIfReady() } }
    var selectedEnhancerModelID: String = "gtcrn-denoise" { didSet { persistIfReady() } }
    var neuralVadEnabled: Bool = false { didSet { persistIfReady() } }
    var selectedVadModelID: String = "silero-vad-v6" { didSet { persistIfReady() } }
    var smartTurnEnabled: Bool = false { didSet { persistIfReady() } }
    var selectedTurnModelID: String = "smart-turn-v3" { didSet { persistIfReady() } }
    var showAdvancedAudio: Bool = false
    var vadSensitivity: Double = 0.75 { didSet { persistIfReady() } }
    var silenceTimeoutMs: Double = 1_200 { didSet { persistIfReady() } }

    // Stage-0 Audio Frontend catalog (mirrors `BUILTIN_MODELS` in `crates/localmoco-core/src/models.rs`)
    let enhancerModels: [ModelOption] = [
        ModelOption(
            id: "gtcrn-denoise",
            name: "GTCRN Clear Voice",
            languageTag: .languageAgnostic,
            paramLabel: "48K",
            sizeLabel: "0.5 MB",
            ramMB: 7,
            ramLabel: "7 MB",
            runtimeLabel: "ONNX FP32",
            latencyLabel: "0.41 ms",
            licenseLabel: "MIT",
            metrics: ModelMetrics(qualityScore: 4, speedScore: 5, qualityLabel: "-14.5pp WER", source: .measured)
        ),
        ModelOption(
            id: "deepfilternet3",
            name: "DeepFilterNet3",
            languageTag: .languageAgnostic,
            paramLabel: "2M",
            sizeLabel: "8.6 MB",
            ramMB: 21,
            ramLabel: "21 MB",
            runtimeLabel: "ONNX FP32",
            latencyLabel: "0.22 ms",
            licenseLabel: "MIT/Apache-2.0",
            metrics: ModelMetrics(qualityScore: 5, speedScore: 5, qualityLabel: "-44dB floor", source: .measured)
        ),
    ]

    let vadModels: [ModelOption] = [
        ModelOption(
            id: "silero-vad-v6",
            name: "Silero VAD v6.3",
            languageTag: .languageAgnostic,
            paramLabel: "260K",
            sizeLabel: "2.2 MB",
            ramMB: 12,
            ramLabel: "12 MB",
            runtimeLabel: "ONNX FP32",
            latencyLabel: "0.06 ms",
            licenseLabel: "MIT",
            metrics: ModelMetrics(qualityScore: 5, speedScore: 5, qualityLabel: "0.92 F1", source: .measured)
        ),
    ]

    let turnModels: [ModelOption] = [
        ModelOption(
            id: "smart-turn-v3",
            name: "Smart Turn v3.2",
            languageTag: .multilingual,
            paramLabel: "8M",
            sizeLabel: "8.7 MB",
            ramMB: 45,
            ramLabel: "45 MB",
            runtimeLabel: "ONNX INT8",
            latencyLabel: "17 ms",
            licenseLabel: "BSD-2-Clause",
            metrics: ModelMetrics(qualityScore: 4, speedScore: 4, qualityLabel: "0.80 F1", source: .measured)
        ),
    ]

    // Models (mirrors `BUILTIN_MODELS` in `crates/localmoco-core/src/models.rs`)
    var selectedAsrModelID: String = "apple-speech-analyzer"
    var selectedCleanupModelID: String = "flowscribe-350m-q4"
    var keepCleanupWarm: Bool = true

    let asrModels: [ModelOption] = [
        ModelOption(
            id: "apple-speech-analyzer",
            name: "Apple SpeechAnalyzer (macOS 26+)",
            languageTag: .englishOnly,
            paramLabel: "OS",
            sizeLabel: "0 MB",
            ramMB: 21,
            ramLabel: "21 MB",
            runtimeLabel: "Apple Silicon",
            latencyLabel: "96 ms",
            licenseLabel: "Apple OS",
            metrics: ModelMetrics(qualityScore: 4, speedScore: 4, qualityLabel: "14.6% WER", source: .measured)
        ),
        ModelOption(
            id: "parakeet-redux-coreml",
            name: "Parakeet-Redux 0.6B",
            languageTag: .euMultilingual,
            paramLabel: "600M",
            sizeLabel: "214 MB",
            ramMB: 874,
            ramLabel: "874 MB",
            runtimeLabel: "CoreML / ANE",
            latencyLabel: "61 ms",
            licenseLabel: "CC-BY-4.0",
            metrics: ModelMetrics(qualityScore: 5, speedScore: 5, qualityLabel: "8.0% WER", source: .measured)
        ),
        ModelOption(
            id: "moonshine-streaming-tiny-en",
            name: "Moonshine Streaming Tiny",
            languageTag: .englishOnly,
            paramLabel: "34M",
            sizeLabel: "45 MB",
            ramMB: 190,
            ramLabel: "190 MB",
            runtimeLabel: "ONNX INT8",
            latencyLabel: "33 ms",
            licenseLabel: "MIT",
            metrics: ModelMetrics(qualityScore: 4, speedScore: 5, qualityLabel: "13.9% WER", source: .measured)
        ),
        ModelOption(
            id: "moonshine-streaming-small-en",
            name: "Moonshine Streaming Small",
            languageTag: .englishOnly,
            paramLabel: "123M",
            sizeLabel: "170 MB",
            ramMB: 304,
            ramLabel: "304 MB",
            runtimeLabel: "ONNX INT8",
            latencyLabel: "58 ms",
            licenseLabel: "MIT",
            metrics: ModelMetrics(qualityScore: 5, speedScore: 5, qualityLabel: "12.5% WER", source: .measured)
        ),
        ModelOption(
            id: "moonshine-v2-en-onnx",
            name: "Moonshine v2 Medium",
            languageTag: .englishOnly,
            paramLabel: "245M",
            sizeLabel: "269 MB",
            ramMB: 687,
            ramLabel: "687 MB",
            runtimeLabel: "ONNX INT8",
            latencyLabel: "89 ms",
            licenseLabel: "MIT",
            metrics: ModelMetrics(qualityScore: 5, speedScore: 4, qualityLabel: "8.3% WER", source: .measured)
        ),
        ModelOption(
            id: "sherpa-zipformer-bilingual-zh-en",
            name: "Zipformer Bilingual (EN + 中文)",
            languageTag: .codeSwitching,
            paramLabel: "65M",
            sizeLabel: "199 MB",
            ramMB: 43,
            ramLabel: "43 MB",
            runtimeLabel: "ONNX INT8",
            latencyLabel: "19 ms",
            licenseLabel: "Apache-2.0",
            metrics: ModelMetrics(qualityScore: 3, speedScore: 5, qualityLabel: "27.7% WER", source: .measured)
        ),
        ModelOption(
            id: "parakeet-realtime-eou-120m",
            name: "Parakeet Realtime EOU",
            languageTag: .englishOnly,
            paramLabel: "120M",
            sizeLabel: "220 MB",
            ramMB: 281,
            ramLabel: "281 MB",
            runtimeLabel: "CoreML / ANE",
            latencyLabel: "7 ms",
            licenseLabel: "NVIDIA Open",
            metrics: ModelMetrics(qualityScore: 2, speedScore: 5, qualityLabel: "30.2% WER", source: .measured)
        ),
        ModelOption(
            id: "voxnexus-asr-en-24m",
            name: "VoxNexus-ASR 24M",
            languageTag: .englishOnly,
            paramLabel: "24M",
            sizeLabel: "27 MB",
            ramMB: 100,
            ramLabel: "100 MB",
            runtimeLabel: "ONNX INT8",
            latencyLabel: "~75 ms",
            licenseLabel: "VoxNexus Community",
            metrics: ModelMetrics(qualityScore: 3, speedScore: 5, qualityLabel: "9.0% WER", source: .reference)
        ),
        ModelOption(
            id: "sensevoice-small",
            name: "SenseVoice Small (EN + 中文)",
            languageTag: .codeSwitching,
            paramLabel: "234M",
            sizeLabel: "240 MB",
            ramMB: 966,
            ramLabel: "966 MB",
            runtimeLabel: "ONNX INT8",
            latencyLabel: "42 ms",
            licenseLabel: "MIT",
            metrics: ModelMetrics(qualityScore: 5, speedScore: 5, qualityLabel: "10.5% WER", source: .measured)
        ),
        ModelOption(
            id: "phonon-2.5-en",
            name: "Phonon-2.5 English (High RAM)",
            languageTag: .englishOnly,
            paramLabel: "600M",
            sizeLabel: "158 MB",
            ramMB: 3761,
            ramLabel: "3.76 GB",
            runtimeLabel: "MLX",
            latencyLabel: "48 ms",
            licenseLabel: "CC-BY-4.0",
            metrics: ModelMetrics(qualityScore: 5, speedScore: 5, qualityLabel: "9.7% WER", source: .measured)
        ),
        ModelOption(
            id: "qwen3-asr-streaming",
            name: "Qwen3-ASR 0.6B (High RAM)",
            languageTag: .codeSwitching,
            paramLabel: "600M",
            sizeLabel: "410 MB",
            ramMB: 1900,
            ramLabel: "1.9 GB",
            runtimeLabel: "ONNX INT8",
            latencyLabel: "~140 ms",
            licenseLabel: "Apache-2.0",
            metrics: nil
        ),
    ]

    let cleanupModels: [ModelOption] = [
        ModelOption(
            id: "flowscribe-350m-q4",
            name: "FlowScribe 350M (Granite-4.0-H Q4)",
            languageTag: .englishOnly,
            paramLabel: "350M",
            sizeLabel: "223 MB",
            ramMB: 244,
            ramLabel: "244 MB",
            runtimeLabel: "Dictation LLM",
            latencyLabel: "102 ms",
            licenseLabel: "Apache-2.0",
            metrics: ModelMetrics(qualityScore: 5, speedScore: 4, qualityLabel: "88% EN ZER", source: .measured)
        ),
        ModelOption(
            id: "spokenly-cleanup-1",
            name: "Spokenly Cleanup 1 (Qwen3 0.6B Q8)",
            languageTag: .codeSwitching,
            paramLabel: "600M",
            sizeLabel: "639 MB",
            ramMB: 341,
            ramLabel: "341 MB",
            runtimeLabel: "Dictation LLM",
            latencyLabel: "69 ms",
            licenseLabel: "Apache-2.0",
            metrics: ModelMetrics(qualityScore: 5, speedScore: 5, qualityLabel: "75% ZH ZER", source: .measured)
        ),
        ModelOption(
            id: "s1-mini-q4",
            name: "S1-mini by Superwhisper",
            languageTag: .englishOnly,
            paramLabel: "600M",
            sizeLabel: "484 MB",
            ramMB: 356,
            ramLabel: "356 MB",
            runtimeLabel: "Dictation LLM",
            latencyLabel: "68 ms",
            licenseLabel: "S1-mini / Apache-2.0",
            metrics: ModelMetrics(qualityScore: 5, speedScore: 5, qualityLabel: "75% EN ZER", source: .measured)
        ),
        ModelOption(
            id: "openvoice-cleanup-0.6b",
            name: "OpenVoice Cleanup (Qwen3 0.6B Q8)",
            languageTag: .englishOnly,
            paramLabel: "600M",
            sizeLabel: "639 MB",
            ramMB: 358,
            ramLabel: "358 MB",
            runtimeLabel: "Dictation LLM",
            latencyLabel: "81 ms",
            licenseLabel: "Apache-2.0",
            metrics: ModelMetrics(qualityScore: 4, speedScore: 4, qualityLabel: "81% EN ZER", source: .measured)
        ),
        ModelOption(
            id: "qwen3-0.6b-q4",
            name: "Qwen 3 0.6B (Q4)",
            languageTag: .codeSwitching,
            paramLabel: "600M",
            sizeLabel: "397 MB",
            ramMB: 355,
            ramLabel: "355 MB",
            runtimeLabel: "Local LLM",
            latencyLabel: "63 ms",
            licenseLabel: "Apache-2.0",
            metrics: ModelMetrics(qualityScore: 2, speedScore: 5, qualityLabel: "45% ZER", source: .measured)
        ),
        ModelOption(
            id: "lfm2-700m-q4",
            name: "Liquid LFM2 700M (Q4)",
            languageTag: .multilingual,
            paramLabel: "700M",
            sizeLabel: "469 MB",
            ramMB: 204,
            ramLabel: "204 MB",
            runtimeLabel: "Local LLM",
            latencyLabel: "100 ms",
            licenseLabel: "LFM Open",
            metrics: ModelMetrics(qualityScore: 1, speedScore: 4, qualityLabel: "5% ZER", source: .measured)
        ),
        ModelOption(
            id: "qwen35-0.8b-q4",
            name: "Qwen 3.5 0.8B (Q4)",
            languageTag: .codeSwitching,
            paramLabel: "800M",
            sizeLabel: "580 MB",
            ramMB: 640,
            ramLabel: "640 MB",
            runtimeLabel: "Local LLM",
            latencyLabel: "~185 ms",
            licenseLabel: "Apache-2.0",
            metrics: nil
        ),
        ModelOption(
            id: "gemma4-e2b-q4",
            name: "Gemma 4 E2B (Q4)",
            languageTag: .multilingual,
            paramLabel: "2B",
            sizeLabel: "1.3 GB",
            ramMB: 1450,
            ramLabel: "1.45 GB",
            runtimeLabel: "Local LLM",
            latencyLabel: "~210 ms",
            licenseLabel: "Gemma Terms",
            metrics: nil
        ),
        ModelOption(
            id: "rules-only",
            name: "Rules Only (No LLM)",
            languageTag: .languageAgnostic,
            paramLabel: "0M",
            sizeLabel: "0 MB",
            ramMB: 0,
            ramLabel: "0 MB",
            runtimeLabel: "Deterministic",
            latencyLabel: "<1 ms",
            licenseLabel: "Apache-2.0",
            metrics: ModelMetrics(qualityScore: 2, speedScore: 5, qualityLabel: "65% ZER", source: .baseline)
        ),
    ]

    // Context & Style
    var adaptiveAppTone: Bool = true { didSet { persistIfReady() } }
    var surroundingCaretContext: Bool = true { didSet { persistIfReady() } }
    var ideSymbolHints: Bool = true { didSet { persistIfReady() } }
    var customVocabulary: [String] = [
        "Localmoco",
        "DictationSession",
        "AXUIElement",
        "UniFFI",
        "localmoco-core",
        "CGEventTap",
    ] { didSet { persistIfReady() } }

    // Privacy (mirrors `PrivacyPolicy::default()` in `crates/localmoco-core/src/context.rs`)
    var allowCloudBoost: Bool = false { didSet { persistIfReady() } }
    var showCloudBoostDrawer: Bool = false
    var cloudEscalationThreshold: Double = 0.78 { didSet { persistIfReady() } }
    var blockedApps: [BlockedAppItem] = [
        BlockedAppItem(id: "com.1password.1password", name: "1Password"),
        BlockedAppItem(id: "com.agilebits.onepassword7", name: "1Password 7"),
        BlockedAppItem(id: "com.apple.keychainaccess", name: "Keychain Access"),
        BlockedAppItem(id: "com.apple.Terminal", name: "Terminal"),
        BlockedAppItem(id: "com.mitchellh.ghostty", name: "Ghostty"),
    ]

    // History
    var showRawASRInHistory: Bool = false { didSet { persistIfReady() } }
    var history: [TranscriptHistoryItem] = [] { didSet { persistIfReady() } }
    var historyErrorMessage: String?

    init(store: LocalmocoStore = .shared) {
        self.store = store
        if let saved = store.load() {
            isHydrating = true
            if let savedFinish = SteelFinish(rawValue: saved.finishRawValue) {
                finish = savedFinish
            }
            if let savedPlacement = HUDPlacementOption(rawValue: saved.hudPlacementRawValue) {
                hudPlacement = savedPlacement
            }
            showLiveWordsInHUD = saved.showLiveWordsInHUD
            soundCuesEnabled = saved.soundCuesEnabled
            launchAtLogin = saved.launchAtLogin
            adaptiveAppTone = saved.adaptiveAppTone
            surroundingCaretContext = saved.surroundingCaretContext
            ideSymbolHints = saved.ideSymbolHints
            customVocabulary = saved.customVocabulary
            allowCloudBoost = saved.allowCloudBoost
            cloudEscalationThreshold = saved.cloudEscalationThreshold
            showRawASRInHistory = saved.showRawASRInHistory
            history = Array(saved.history.prefix(50))
            if let savedClearVoice = saved.clearVoiceEnabled {
                clearVoiceEnabled = savedClearVoice
            }
            if let savedEnhancer = saved.selectedEnhancerModelID,
               enhancerModels.contains(where: { $0.id == savedEnhancer })
            {
                selectedEnhancerModelID = savedEnhancer
            }
            if let savedNeuralVad = saved.neuralVadEnabled {
                neuralVadEnabled = savedNeuralVad
            }
            if let savedVad = saved.selectedVadModelID,
               vadModels.contains(where: { $0.id == savedVad })
            {
                selectedVadModelID = savedVad
            }
            if let savedSmartTurn = saved.smartTurnEnabled {
                smartTurnEnabled = savedSmartTurn
            }
            if let savedTurn = saved.selectedTurnModelID,
               turnModels.contains(where: { $0.id == savedTurn })
            {
                selectedTurnModelID = savedTurn
            }
            if let savedSensitivity = saved.vadSensitivity {
                vadSensitivity = min(0.95, max(0.1, savedSensitivity))
            }
            if let savedTimeout = saved.silenceTimeoutMs {
                silenceTimeoutMs = Double(min(2_500, max(500, savedTimeout)))
            }
            isHydrating = false
        }
    }

    var privacyStatusLabel: String {
        allowCloudBoost ? "Hybrid Boost" : "100% On-Device"
    }

    /// True while a dictation session or active HUD state is underway,
    /// switching the menu bar icon from the outlined B1/B4 keycap to the solid B3 cutout.
    var isMenuBarActive: Bool {
        switch hudState {
        case .listening, .streaming, .finalizing, .privacyLocked:
            true
        case .idle, .captured, .inserted:
            false
        }
    }

    func addVocabularyTerm(_ raw: String) -> Bool {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !customVocabulary.contains(trimmed) else { return false }
        customVocabulary.append(trimmed)
        return true
    }

    func removeVocabularyTerm(_ term: String) {
        customVocabulary.removeAll { $0 == term }
    }

    func isAppBlocked(bundleID: String) -> Bool {
        LocalmocoCore.isAppBlocked(bundleID)
    }

    func recordHistory(appName: String, latencyMs: Int, rawText: String, cleanedText: String) {
        let item = TranscriptHistoryItem(
            id: UUID(),
            appName: appName,
            timestamp: Date(),
            latencyMs: latencyMs,
            rawText: rawText,
            cleanedText: cleanedText
        )
        historyErrorMessage = nil
        // Single capped assignment publishes exactly one snapshot to the background writer.
        history = Array(([item] + history).prefix(50))
    }

    @discardableResult
    func clearHistory() -> Bool {
        let clearedSnapshot = makePersistedSnapshot(historyOverride: [])
        do {
            try store.saveSync(clearedSnapshot)
            isHydrating = true
            history = []
            isHydrating = false
            historyErrorMessage = nil
            return true
        } catch {
            historyErrorMessage = "Could not clear saved history: \(error.localizedDescription)"
            return false
        }
    }

    func flushPersistence() {
        store.flush()
    }

    private func makePersistedSnapshot(
        historyOverride: [TranscriptHistoryItem]? = nil
    ) -> PersistedAppState {
        PersistedAppState(
            finishRawValue: finish.rawValue,
            hudPlacementRawValue: hudPlacement.rawValue,
            showLiveWordsInHUD: showLiveWordsInHUD,
            soundCuesEnabled: soundCuesEnabled,
            launchAtLogin: launchAtLogin,
            adaptiveAppTone: adaptiveAppTone,
            surroundingCaretContext: surroundingCaretContext,
            ideSymbolHints: ideSymbolHints,
            customVocabulary: customVocabulary,
            allowCloudBoost: allowCloudBoost,
            cloudEscalationThreshold: cloudEscalationThreshold,
            showRawASRInHistory: showRawASRInHistory,
            history: historyOverride ?? history,
            clearVoiceEnabled: clearVoiceEnabled,
            selectedEnhancerModelID: selectedEnhancerModelID,
            neuralVadEnabled: neuralVadEnabled,
            selectedVadModelID: selectedVadModelID,
            smartTurnEnabled: smartTurnEnabled,
            selectedTurnModelID: selectedTurnModelID,
            vadSensitivity: vadSensitivity,
            silenceTimeoutMs: Int(silenceTimeoutMs.rounded())
        )
    }

    private func persistIfReady() {
        guard !isHydrating else { return }
        store.saveAsync(makePersistedSnapshot())
    }
}
