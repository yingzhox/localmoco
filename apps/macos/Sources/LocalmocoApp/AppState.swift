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
    let sizeLabel: String
    let runtimeLabel: String
    let latencyLabel: String

    var summaryLine: String {
        "\(sizeLabel) · \(runtimeLabel) · \(latencyLabel)"
    }

    /// Temporary Swift mirror of `check_language_compatibility` until UniFFI (`localmoco-ffi`) is wired in M2b.
    func compatibility(with mode: LanguageModeOption) -> ModelCompatibility {
        switch mode {
        case .english:
            return .compatible
        case .autoDetect:
            if languageTag == .englishOnly {
                return .incompatible("English-only model cannot auto-detect other languages")
            }
            return .compatible
        case .codeSwitchZhEn:
            switch languageTag {
            case .codeSwitching, .languageAgnostic:
                return .compatible
            case .multilingual:
                return .limited("Not tuned for mid-sentence code-switching")
            case .euMultilingual:
                return .incompatible("Does not support Chinese (`zh`)")
            case .englishOnly:
                return .incompatible("English-only model does not support code-switching")
            }
        }
    }
}

struct BlockedAppItem: Identifiable, Sendable {
    let id: String
    let name: String
}

struct TranscriptHistoryItem: Identifiable, Sendable {
    let id: UUID
    let appName: String
    let timestamp: Date
    let latencyMs: Int
    let rawText: String
    let cleanedText: String
}

/// Shared UI state for the menu bar, floating HUD, and Zen Settings window.
/// TODO(M2b): Replace temporary Swift mirrors (`asrModels`, `cleanupModels`, `blockedApps`,
/// and `ModelOption.compatibility`) with UniFFI bindings from `crates/localmoco-ffi`.
@MainActor
@Observable
final class LocalmocoAppState {
    // Visual theme & HUD
    var finish: SteelFinish = .brushedSteel
    var selectedSettingsTab: SettingsTab = .general
    var hudState: DictationHUDState = .idle
    var isHUDVisible: Bool = false
    var isHotkeyActive: Bool = false
    var liveAmplitude: Double = 0.0

    // General
    var pushToTalkLabel: String = "Right ⌘"
    var handsFreeLabel: String = "2× Right ⌘"
    var hudPlacement: HUDPlacementOption = .bottomCenter
    var showLiveWordsInHUD: Bool = true
    var soundCuesEnabled: Bool = true
    var launchAtLogin: Bool = true

    // Voice & Audio
    var selectedMicrophone: String = "System Default Microphone"
    var availableMicrophones: [String] = [
        "System Default Microphone",
    ]
    var languageMode: LanguageModeOption = .english
    var showAdvancedAudio: Bool = false
    var vadSensitivity: Double = 0.75

    // Models (mirrors `BUILTIN_MODELS` in `crates/localmoco-core/src/models.rs`)
    var selectedAsrModelID: String = "parakeet-redux-coreml"
    var selectedCleanupModelID: String = "qwen35-0.8b-q4"
    var keepCleanupWarm: Bool = true

    let asrModels: [ModelOption] = [
        ModelOption(
            id: "parakeet-redux-coreml",
            name: "Parakeet-Redux 0.6B",
            languageTag: .euMultilingual,
            sizeLabel: "178 MB",
            runtimeLabel: "Apple Neural Engine",
            latencyLabel: "~95 ms tail"
        ),
        ModelOption(
            id: "moonshine-v2-en-onnx",
            name: "Moonshine v2 Medium",
            languageTag: .englishOnly,
            sizeLabel: "245 MB",
            runtimeLabel: "ONNX CoreML",
            latencyLabel: "~115 ms tail"
        ),
        ModelOption(
            id: "qwen3-asr-streaming",
            name: "Qwen3-ASR Streaming",
            languageTag: .codeSwitching,
            sizeLabel: "410 MB",
            runtimeLabel: "Metal / ANE",
            latencyLabel: "~140 ms tail"
        ),
    ]

    let cleanupModels: [ModelOption] = [
        ModelOption(
            id: "qwen35-0.8b-q4",
            name: "Qwen 3.5 0.8B (Q4)",
            languageTag: .codeSwitching,
            sizeLabel: "580 MB active",
            runtimeLabel: "Local LLM",
            latencyLabel: "~145 ms"
        ),
        ModelOption(
            id: "gemma4-e2b-q4",
            name: "Gemma 4 E2B (Q4)",
            languageTag: .multilingual,
            sizeLabel: "1.3 GB active",
            runtimeLabel: "Local LLM",
            latencyLabel: "~210 ms"
        ),
        ModelOption(
            id: "rules-only",
            name: "Rules Only (No LLM)",
            languageTag: .languageAgnostic,
            sizeLabel: "0 MB",
            runtimeLabel: "Deterministic",
            latencyLabel: "<5 ms"
        ),
    ]

    // Context & Style
    var adaptiveAppTone: Bool = true
    var surroundingCaretContext: Bool = true
    var ideSymbolHints: Bool = true
    var customVocabulary: [String] = [
        "Localmoco",
        "DictationSession",
        "AXUIElement",
        "UniFFI",
        "localmoco-core",
        "CGEventTap",
    ]

    // Privacy (mirrors `PrivacyPolicy::default()` in `crates/localmoco-core/src/context.rs`)
    var allowCloudBoost: Bool = false
    var showCloudBoostDrawer: Bool = false
    var cloudEscalationThreshold: Double = 0.78
    var blockedApps: [BlockedAppItem] = [
        BlockedAppItem(id: "com.1password.1password", name: "1Password"),
        BlockedAppItem(id: "com.agilebits.onepassword7", name: "1Password 7"),
        BlockedAppItem(id: "com.apple.keychainaccess", name: "Keychain Access"),
        BlockedAppItem(id: "com.apple.Terminal", name: "Terminal"),
        BlockedAppItem(id: "com.mitchellh.ghostty", name: "Ghostty"),
    ]

    // History
    var showRawASRInHistory: Bool = false
    var history: [TranscriptHistoryItem] = []

    var privacyStatusLabel: String {
        allowCloudBoost ? "Hybrid Boost" : "100% On-Device"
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
        guard !bundleID.isEmpty else { return false }
        return blockedApps.contains { $0.id.caseInsensitiveCompare(bundleID) == .orderedSame }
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
        history.insert(item, at: 0)
        if history.count > 50 {
            history.removeLast(history.count - 50)
        }
    }
}
