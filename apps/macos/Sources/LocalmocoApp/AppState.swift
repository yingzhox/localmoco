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

struct ModelOption: Identifiable, Sendable {
    let id: String
    let name: String
    let languageTag: ModelLanguageTag
    let paramLabel: String
    let sizeLabel: String
    let ramLabel: String
    let runtimeLabel: String
    let latencyLabel: String
    let licenseLabel: String

    var summaryLine: String {
        "\(paramLabel) · \(sizeLabel) · \(ramLabel) · \(runtimeLabel) · \(latencyLabel) · \(licenseLabel)"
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

    // Voice & Audio
    var selectedMicrophone: String = "System Default Microphone"
    var availableMicrophones: [String] = [
        "System Default Microphone",
    ]
    var languageMode: LanguageModeOption = .english
    var showAdvancedAudio: Bool = false
    var vadSensitivity: Double = 0.75

    // Models (mirrors `BUILTIN_MODELS` in `crates/localmoco-core/src/models.rs`)
    var selectedAsrModelID: String = "apple-speech-analyzer"
    var selectedCleanupModelID: String = "openvoice-cleanup-0.6b"
    var keepCleanupWarm: Bool = true

    let asrModels: [ModelOption] = [
        ModelOption(
            id: "apple-speech-analyzer",
            name: "Apple SpeechAnalyzer (macOS 26+)",
            languageTag: .englishOnly,
            paramLabel: "OS",
            sizeLabel: "0 MB",
            ramLabel: "~0 MB app RAM",
            runtimeLabel: "Apple Silicon",
            latencyLabel: "~85 ms tail",
            licenseLabel: "Apple OS"
        ),
        ModelOption(
            id: "parakeet-redux-coreml",
            name: "Parakeet-Redux 0.6B",
            languageTag: .euMultilingual,
            paramLabel: "600M",
            sizeLabel: "178 MB",
            ramLabel: "~240 MB ANE",
            runtimeLabel: "CoreML / ANE",
            latencyLabel: "~95 ms tail",
            licenseLabel: "CC-BY-4.0"
        ),
        ModelOption(
            id: "moonshine-streaming-tiny-en",
            name: "Moonshine Streaming Tiny",
            languageTag: .englishOnly,
            paramLabel: "34M",
            sizeLabel: "34 MB",
            ramLabel: "~130 MB RAM",
            runtimeLabel: "ONNX INT8",
            latencyLabel: "~65 ms tail",
            licenseLabel: "MIT"
        ),
        ModelOption(
            id: "moonshine-streaming-small-en",
            name: "Moonshine Streaming Small",
            languageTag: .englishOnly,
            paramLabel: "123M",
            sizeLabel: "170 MB",
            ramLabel: "~380 MB RAM",
            runtimeLabel: "ONNX INT8",
            latencyLabel: "~105 ms tail",
            licenseLabel: "MIT"
        ),
        ModelOption(
            id: "moonshine-v2-en-onnx",
            name: "Moonshine v2 Medium",
            languageTag: .englishOnly,
            paramLabel: "245M",
            sizeLabel: "245 MB",
            ramLabel: "~480 MB RAM",
            runtimeLabel: "ONNX INT8",
            latencyLabel: "~115 ms tail",
            licenseLabel: "MIT"
        ),
        ModelOption(
            id: "sherpa-zipformer-bilingual-zh-en",
            name: "Zipformer Bilingual (EN + 中文)",
            languageTag: .codeSwitching,
            paramLabel: "65M",
            sizeLabel: "95 MB",
            ramLabel: "~240 MB RAM",
            runtimeLabel: "ONNX INT8",
            latencyLabel: "~110 ms tail",
            licenseLabel: "Apache-2.0"
        ),
        ModelOption(
            id: "parakeet-realtime-eou-120m",
            name: "Parakeet Realtime EOU",
            languageTag: .englishOnly,
            paramLabel: "120M",
            sizeLabel: "135 MB",
            ramLabel: "~340 MB RAM",
            runtimeLabel: "ONNX INT8",
            latencyLabel: "~90 ms tail",
            licenseLabel: "NVIDIA Open"
        ),
        ModelOption(
            id: "voxnexus-asr-en-24m",
            name: "VoxNexus-ASR 24M",
            languageTag: .englishOnly,
            paramLabel: "24M",
            sizeLabel: "27 MB",
            ramLabel: "~100 MB RAM",
            runtimeLabel: "ONNX INT8",
            latencyLabel: "~75 ms tail",
            licenseLabel: "VoxNexus Community"
        ),
        ModelOption(
            id: "qwen3-asr-streaming",
            name: "Qwen3-ASR 0.6B (High RAM)",
            languageTag: .codeSwitching,
            paramLabel: "600M",
            sizeLabel: "410 MB",
            ramLabel: "~1.9 GB RAM",
            runtimeLabel: "ONNX INT8",
            latencyLabel: "~140 ms tail",
            licenseLabel: "Apache-2.0"
        ),
    ]

    let cleanupModels: [ModelOption] = [
        ModelOption(
            id: "openvoice-cleanup-0.6b",
            name: "OpenVoice Cleanup (Qwen3 0.6B)",
            languageTag: .codeSwitching,
            paramLabel: "600M",
            sizeLabel: "450 MB",
            ramLabel: "~480 MB RAM",
            runtimeLabel: "Dictation LLM",
            latencyLabel: "~150 ms",
            licenseLabel: "Apache-2.0"
        ),
        ModelOption(
            id: "s1-mini-q4",
            name: "S1-mini by Superwhisper",
            languageTag: .codeSwitching,
            paramLabel: "600M",
            sizeLabel: "462 MB",
            ramLabel: "~480 MB RAM",
            runtimeLabel: "Dictation LLM",
            latencyLabel: "~145 ms",
            licenseLabel: "S1-mini / Apache-2.0"
        ),
        ModelOption(
            id: "qwen3-0.6b-q4",
            name: "Qwen 3 0.6B (Q4)",
            languageTag: .codeSwitching,
            paramLabel: "600M",
            sizeLabel: "450 MB",
            ramLabel: "~450 MB RAM",
            runtimeLabel: "Local LLM",
            latencyLabel: "~175 ms",
            licenseLabel: "Apache-2.0"
        ),
        ModelOption(
            id: "lfm2-700m-q4",
            name: "Liquid LFM2 700M (Q4)",
            languageTag: .multilingual,
            paramLabel: "700M",
            sizeLabel: "470 MB",
            ramLabel: "~470 MB RAM",
            runtimeLabel: "Local LLM",
            latencyLabel: "~142 ms",
            licenseLabel: "LFM Open"
        ),
        ModelOption(
            id: "qwen35-0.8b-q4",
            name: "Qwen 3.5 0.8B (Q4)",
            languageTag: .codeSwitching,
            paramLabel: "800M",
            sizeLabel: "580 MB",
            ramLabel: "~640 MB RAM",
            runtimeLabel: "Local LLM",
            latencyLabel: "~185 ms",
            licenseLabel: "Apache-2.0"
        ),
        ModelOption(
            id: "gemma4-e2b-q4",
            name: "Gemma 4 E2B (Q4)",
            languageTag: .multilingual,
            paramLabel: "2B",
            sizeLabel: "1.3 GB",
            ramLabel: "~1.45 GB RAM",
            runtimeLabel: "Local LLM",
            latencyLabel: "~210 ms",
            licenseLabel: "Gemma Terms"
        ),
        ModelOption(
            id: "rules-only",
            name: "Rules Only (No LLM)",
            languageTag: .languageAgnostic,
            paramLabel: "0M",
            sizeLabel: "0 MB",
            ramLabel: "0 MB RAM",
            runtimeLabel: "Deterministic",
            latencyLabel: "<5 ms",
            licenseLabel: "Apache-2.0"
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
            history: historyOverride ?? history
        )
    }

    private func persistIfReady() {
        guard !isHydrating else { return }
        store.saveAsync(makePersistedSnapshot())
    }
}
