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
    // Stage-0 Audio Frontend preferences (optional for backwards-compatible state.json decoding).
    var clearVoiceEnabled: Bool?
    var selectedEnhancerModelID: String?
    var neuralVadEnabled: Bool?
    var selectedVadModelID: String?
    var smartTurnEnabled: Bool?
    var selectedTurnModelID: String?
    var vadSensitivity: Double?
    var silenceTimeoutMs: Int?
}

/// Privacy-safe local JSON store under `~/Library/Application Support/Localmoco/state.json`
/// written atomically with owner-only (`0600`) permissions on a dedicated serial queue.
final class LocalmocoStore: Sendable {
    static let shared = LocalmocoStore()

    enum StoreError: LocalizedError {
        case unavailableLocation

        var errorDescription: String? {
            switch self {
            case .unavailableLocation:
                "Local storage directory is unavailable."
            }
        }
    }

    private let fileURL: URL?
    private let writeQueue = DispatchQueue(label: "dev.localmoco.store", qos: .utility)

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
        guard let fileURL else { return nil }
        return writeQueue.sync {
            guard FileManager.default.fileExists(atPath: fileURL.path) else {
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
    }

    /// Enqueues an ordered background write so disk I/O stays off the main actor and
    /// dictation insertion path.
    func saveAsync(_ state: PersistedAppState) {
        guard let fileURL else { return }
        writeQueue.async {
            try? Self.writeSnapshot(state, to: fileURL)
        }
    }

    /// Performs a synchronous ordered write on the store's serial queue and throws on failure
    /// (used by explicit destructive actions such as clearing saved history).
    func saveSync(_ state: PersistedAppState) throws {
        guard let fileURL else {
            throw StoreError.unavailableLocation
        }
        try writeQueue.sync {
            try Self.writeSnapshot(state, to: fileURL)
        }
    }

    /// Waits for all previously enqueued asynchronous writes to finish before normal app exit.
    func flush() {
        writeQueue.sync {}
    }

    private static func writeSnapshot(_ state: PersistedAppState, to fileURL: URL) throws {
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
        try FileManager.default.setAttributes(
            [.posixPermissions: 0o600],
            ofItemAtPath: fileURL.path
        )
    }
}
