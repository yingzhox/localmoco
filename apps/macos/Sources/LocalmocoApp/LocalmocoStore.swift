import Foundation

/// Serializable snapshot of user preferences and strictly local dictation history.
struct PersistedAppState: Codable, Sendable {
    var finishRawValue: String
    var hudPlacementRawValue: String
    var showLiveWordsInHUD: Bool
    var soundCuesEnabled: Bool
    var launchAtLogin: Bool
    var adaptiveAppTone: Bool
    var surroundingCaretContext: Bool
    var ideSymbolHints: Bool
    var customVocabulary: [String]
    var allowCloudBoost: Bool
    var cloudEscalationThreshold: Double
    var showRawASRInHistory: Bool
    var history: [TranscriptHistoryItem]
}

/// Privacy-safe local JSON store under `~/Library/Application Support/Localmoco/state.json`
/// written with owner-only (`0600`) permissions.
@MainActor
final class LocalmocoStore {
    static let shared = LocalmocoStore()

    private let fileURL: URL?

    init(fileURL: URL? = LocalmocoStore.defaultFileURL()) {
        self.fileURL = fileURL
    }

    private static func defaultFileURL() -> URL? {
        guard let appSupport = FileManager.default.urls(
            for: .applicationSupportDirectory,
            in: .userDomainMask
        ).first else {
            return nil
        }
        return appSupport
            .appendingPathComponent("Localmoco", isDirectory: true)
            .appendingPathComponent("state.json", isDirectory: false)
    }

    func load() -> PersistedAppState? {
        guard let fileURL, FileManager.default.fileExists(atPath: fileURL.path) else {
            return nil
        }
        do {
            let data = try Data(contentsOf: fileURL)
            let decoder = JSONDecoder()
            decoder.dateDecodingStrategy = .iso8601
            return try decoder.decode(PersistedAppState.self, from: data)
        } catch {
            return nil
        }
    }

    func save(_ state: PersistedAppState) {
        guard let fileURL else { return }
        do {
            let dirURL = fileURL.deletingLastPathComponent()
            try FileManager.default.createDirectory(
                at: dirURL,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
            let encoder = JSONEncoder()
            encoder.dateEncodingStrategy = .iso8601
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(state)
            try data.write(to: fileURL, options: .atomic)
            try? FileManager.default.setAttributes(
                [.posixPermissions: 0o600],
                ofItemAtPath: fileURL.path
            )
        } catch {
            // Non-fatal: keep running cleanly in-memory if disk persistence is unavailable.
        }
    }
}
