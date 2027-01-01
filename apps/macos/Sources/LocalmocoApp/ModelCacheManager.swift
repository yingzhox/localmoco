import AppKit
import Foundation
import Observation

/// Coordinates off-main-actor inspection and cleanup of the local `ModelStore` cache
/// (`~/Library/Caches/Localmoco/models`) via `localmoco-ffi`.
@MainActor
@Observable
final class ModelCacheManager {
    var statuses: [String: LocalmocoCore.ModelCacheStatus] = [:]
    var totalCacheBytes: UInt64 = 0
    var busyModelIDs: Set<String> = []
    var lastErrorMessage: String?

    var formattedTotalCacheSize: String {
        if totalCacheBytes == 0 {
            return "0 MB"
        }
        let formatter = ByteCountFormatter()
        formatter.allowedUnits = [.useMB, .useGB]
        formatter.countStyle = .file
        return formatter.string(fromByteCount: Int64(min(totalCacheBytes, UInt64(Int64.max))))
    }

    func refresh(modelIDs: [String]) async {
        let cacheDir = LocalmocoCore.defaultModelCacheDirectory
        let (nextStatuses, nextTotal) = await Task.detached(priority: .utility) {
            var map: [String: LocalmocoCore.ModelCacheStatus] = [:]
            for id in modelIDs {
                map[id] = LocalmocoCore.modelCacheStatus(modelID: id, cacheDir: cacheDir)
            }
            let total = LocalmocoCore.totalModelCacheBytes(cacheDir: cacheDir)
            return (map, total)
        }.value
        statuses = nextStatuses
        totalCacheBytes = nextTotal
    }

    func remove(modelID: String, allModelIDs: [String]) async {
        guard !busyModelIDs.contains(modelID) else { return }
        busyModelIDs.insert(modelID)
        lastErrorMessage = nil
        defer { busyModelIDs.remove(modelID) }

        let cacheDir = LocalmocoCore.defaultModelCacheDirectory
        do {
            _ = try await Task.detached(priority: .userInitiated) {
                try LocalmocoCore.removeModel(modelID: modelID, cacheDir: cacheDir)
            }.value
        } catch {
            lastErrorMessage = error.localizedDescription
        }
        await refresh(modelIDs: allModelIDs)
    }

    func openCacheFolder() {
        let path = LocalmocoCore.defaultModelCacheDirectory
        let url = URL(fileURLWithPath: path, isDirectory: true)
        do {
            try FileManager.default.createDirectory(
                at: url,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
            lastErrorMessage = nil
            NSWorkspace.shared.open(url)
        } catch {
            lastErrorMessage = "Could not open model cache folder: \(error.localizedDescription)"
        }
    }
}
