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

    /// Hydrates active RAM, typical latency, and benchmark metrics directly from `localmoco-core`
    /// via `localmoco-ffi`, keeping Rust as the single source of truth for measured numbers.
    init(
        id: String,
        name: String,
        languageTag: ModelLanguageTag,
        paramLabel: String,
        sizeLabel: String,
        runtimeLabel: String,
        licenseLabel: String,
        latencyLabelOverride: String? = nil
    ) {
        self.id = id
        self.name = name
        self.languageTag = languageTag
        self.paramLabel = paramLabel
        self.sizeLabel = sizeLabel
        self.runtimeLabel = runtimeLabel
        self.licenseLabel = licenseLabel

        if let snapshot = LocalmocoCore.modelMetrics(modelID: id) {
            self.ramMB = snapshot.activeRamMB
            self.ramLabel = Self.formatRamLabel(snapshot.activeRamMB)
            self.metrics = snapshot.metrics
            if let latencyLabelOverride {
                self.latencyLabel = latencyLabelOverride
            } else {
                let prefix = snapshot.metrics?.source == .measured ? "" : "~"
                self.latencyLabel = "\(prefix)\(snapshot.typicalLatencyMs) ms"
            }
        } else {
            self.ramMB = 0
            self.ramLabel = "0 MB"
            self.metrics = nil
            self.latencyLabel = latencyLabelOverride ?? "—"
        }
    }

    private static func formatRamLabel(_ ramMB: Int) -> String {
        if ramMB >= 1000 {
            let gb = Double(ramMB) / 1000.0
            let formatted = ramMB % 100 == 0 ? String(format: "%.1f", gb) : String(format: "%.2f", gb)
            return "\(formatted) GB"
        }
        return "\(ramMB) MB"
    }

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
    @ObservationIgnored private var pendingPersistTask: Task<Void, Never>?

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

    // Stage-0 Audio Frontend catalog (metrics hydrated from `crates/localmoco-core/src/models.rs`)
    let enhancerModels: [ModelOption] = [
        ModelOption(
            id: "gtcrn-denoise",
            name: "GTCRN Clear Voice",
            languageTag: .languageAgnostic,
            paramLabel: "48K",
            sizeLabel: "0.5 MB",
            runtimeLabel: "ONNX FP32",
            licenseLabel: "MIT",
            latencyLabelOverride: "0.41 ms"
        ),
        ModelOption(
            id: "deepfilternet3",
            name: "DeepFilterNet3",
            languageTag: .languageAgnostic,
            paramLabel: "2M",
            sizeLabel: "8.6 MB",
            runtimeLabel: "ONNX FP32",
            licenseLabel: "MIT/Apache-2.0",
            latencyLabelOverride: "0.22 ms"
        ),
    ]

    let vadModels: [ModelOption] = [
        ModelOption(
            id: "silero-vad-v6",
            name: "Silero VAD v6.3",
            languageTag: .languageAgnostic,
            paramLabel: "260K",
            sizeLabel: "2.2 MB",
            runtimeLabel: "ONNX FP32",
            licenseLabel: "MIT",
            latencyLabelOverride: "0.06 ms"
        ),
    ]

    let turnModels: [ModelOption] = [
        ModelOption(
            id: "smart-turn-v3",
            name: "Smart Turn v3.2",
            languageTag: .multilingual,
            paramLabel: "8M",
            sizeLabel: "8.7 MB",
            runtimeLabel: "ONNX INT8",
            licenseLabel: "BSD-2-Clause"
        ),
    ]

    // Models (metrics hydrated from `crates/localmoco-core/src/models.rs` via `localmoco-ffi`)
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
            runtimeLabel: "Apple Silicon",
            licenseLabel: "Apple OS"
        ),
        ModelOption(
            id: "parakeet-redux-coreml",
            name: "Parakeet-Redux 0.6B",
            languageTag: .euMultilingual,
            paramLabel: "600M",
            sizeLabel: "214 MB",
            runtimeLabel: "CoreML GPU",
            licenseLabel: "CC-BY-4.0"
        ),
        ModelOption(
            id: "moonshine-streaming-tiny-en",
            name: "Moonshine Streaming Tiny",
            languageTag: .englishOnly,
            paramLabel: "34M",
            sizeLabel: "45 MB",
            runtimeLabel: "ONNX INT8",
            licenseLabel: "MIT"
        ),
        ModelOption(
            id: "moonshine-streaming-small-en",
            name: "Moonshine Streaming Small",
            languageTag: .englishOnly,
            paramLabel: "123M",
            sizeLabel: "142 MB",
            runtimeLabel: "ONNX INT8",
            licenseLabel: "MIT"
        ),
        ModelOption(
            id: "moonshine-v2-en-onnx",
            name: "Moonshine v2 Medium",
            languageTag: .englishOnly,
            paramLabel: "245M",
            sizeLabel: "269 MB",
            runtimeLabel: "ONNX INT8",
            licenseLabel: "MIT"
        ),
        ModelOption(
            id: "sherpa-zipformer-bilingual-zh-en",
            name: "Zipformer Bilingual (EN + 中文)",
            languageTag: .codeSwitching,
            paramLabel: "65M",
            sizeLabel: "199 MB",
            runtimeLabel: "ONNX INT8",
            licenseLabel: "Apache-2.0"
        ),
        ModelOption(
            id: "parakeet-realtime-eou-120m",
            name: "Parakeet Realtime EOU",
            languageTag: .englishOnly,
            paramLabel: "120M",
            sizeLabel: "220 MB",
            runtimeLabel: "CoreML / ANE",
            licenseLabel: "NVIDIA Open"
        ),
        ModelOption(
            id: "voxnexus-asr-en-24m",
            name: "VoxNexus-ASR 24M",
            languageTag: .englishOnly,
            paramLabel: "24M",
            sizeLabel: "27 MB",
            runtimeLabel: "ONNX INT8",
            licenseLabel: "VoxNexus Community"
        ),
        ModelOption(
            id: "sensevoice-small",
            name: "SenseVoice Small (EN + 中文)",
            languageTag: .codeSwitching,
            paramLabel: "234M",
            sizeLabel: "240 MB",
            runtimeLabel: "ONNX INT8",
            licenseLabel: "MIT"
        ),
        ModelOption(
            id: "phonon-2.5-en",
            name: "Phonon-2.5 English (High RAM)",
            languageTag: .englishOnly,
            paramLabel: "600M",
            sizeLabel: "158 MB",
            runtimeLabel: "MLX",
            licenseLabel: "CC-BY-4.0"
        ),
        ModelOption(
            id: "qwen3-asr-streaming",
            name: "Qwen3-ASR 0.6B (High RAM)",
            languageTag: .codeSwitching,
            paramLabel: "600M",
            sizeLabel: "410 MB",
            runtimeLabel: "ONNX INT8",
            licenseLabel: "Apache-2.0"
        ),
    ]

    let cleanupModels: [ModelOption] = [
        ModelOption(
            id: "flowscribe-350m-q4",
            name: "FlowScribe 350M (Granite-4.0-H Q4)",
            languageTag: .englishOnly,
            paramLabel: "350M",
            sizeLabel: "223 MB",
            runtimeLabel: "Dictation LLM",
            licenseLabel: "Apache-2.0"
        ),
        ModelOption(
            id: "spokenly-cleanup-1",
            name: "Spokenly Cleanup 1 (Qwen3 0.6B Q8)",
            languageTag: .codeSwitching,
            paramLabel: "600M",
            sizeLabel: "639 MB",
            runtimeLabel: "Dictation LLM",
            licenseLabel: "Apache-2.0"
        ),
        ModelOption(
            id: "s1-mini-q4",
            name: "S1-mini by Superwhisper",
            languageTag: .englishOnly,
            paramLabel: "600M",
            sizeLabel: "484 MB",
            runtimeLabel: "Dictation LLM",
            licenseLabel: "S1-mini / Apache-2.0"
        ),
        ModelOption(
            id: "openvoice-cleanup-0.6b",
            name: "OpenVoice Cleanup (Qwen3 0.6B Q8)",
            languageTag: .englishOnly,
            paramLabel: "600M",
            sizeLabel: "639 MB",
            runtimeLabel: "Dictation LLM",
            licenseLabel: "Apache-2.0"
        ),
        ModelOption(
            id: "qwen3-0.6b-q4",
            name: "Qwen 3 0.6B (Q4)",
            languageTag: .codeSwitching,
            paramLabel: "600M",
            sizeLabel: "397 MB",
            runtimeLabel: "Local LLM",
            licenseLabel: "Apache-2.0"
        ),
        ModelOption(
            id: "lfm2-700m-q4",
            name: "Liquid LFM2 700M (Q4)",
            languageTag: .multilingual,
            paramLabel: "700M",
            sizeLabel: "469 MB",
            runtimeLabel: "Local LLM",
            licenseLabel: "LFM Open"
        ),
        ModelOption(
            id: "qwen35-0.8b-q4",
            name: "Qwen 3.5 0.8B (Q4)",
            languageTag: .codeSwitching,
            paramLabel: "800M",
            sizeLabel: "580 MB",
            runtimeLabel: "Local LLM",
            licenseLabel: "Apache-2.0"
        ),
        ModelOption(
            id: "gemma4-e2b-q4",
            name: "Gemma 4 E2B (Q4)",
            languageTag: .multilingual,
            paramLabel: "2B",
            sizeLabel: "1.3 GB",
            runtimeLabel: "Local LLM",
            licenseLabel: "Gemma Terms"
        ),
        ModelOption(
            id: "rules-only",
            name: "Rules Only (No LLM)",
            languageTag: .languageAgnostic,
            paramLabel: "0M",
            sizeLabel: "0 MB",
            runtimeLabel: "Deterministic",
            licenseLabel: "Apache-2.0",
            latencyLabelOverride: "<1 ms"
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
        pendingPersistTask?.cancel()
        pendingPersistTask = Task { @MainActor [weak self] in
            try? await Task.sleep(for: .milliseconds(250))
            guard let self, !Task.isCancelled else { return }
            self.store.saveAsync(self.makePersistedSnapshot())
        }
    }
}
