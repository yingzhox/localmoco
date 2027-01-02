import AppKit
import Foundation
import Observation

/// Coordinates off-main-actor inspection, verified streaming downloads (R2 mirror first with
/// pinned upstream fallback), and cleanup of the local `ModelStore` cache
/// (`~/Library/Caches/Localmoco/models`) via `localmoco-ffi`.
@MainActor
@Observable
final class ModelCacheManager {
    var statuses: [String: LocalmocoCore.ModelCacheStatus] = [:]
    var totalCacheBytes: UInt64? = 0
    var busyModelIDs: Set<String> = []
    /// Fractional download progress (`0.0...1.0`) for active model downloads.
    var downloadProgress: [String: Double] = [:]
    /// Models currently undergoing Rust SHA-256 checksum verification & atomic install.
    var verifyingModelIDs: Set<String> = []
    var lastErrorMessage: String?
    @ObservationIgnored private var refreshGeneration: UInt64 = 0
    @ObservationIgnored private var activeDownloadHandles: [String: StreamingDownloadHandle] = [:]
    @ObservationIgnored private var cancelledModelIDs: Set<String> = []

    var formattedTotalCacheSize: String {
        guard let totalCacheBytes else {
            return "Unavailable"
        }
        if totalCacheBytes == 0 {
            return "0 MB"
        }
        let formatter = ByteCountFormatter()
        formatter.allowedUnits = [.useMB, .useGB]
        formatter.countStyle = .file
        return formatter.string(fromByteCount: Int64(min(totalCacheBytes, UInt64(Int64.max))))
    }

    func refresh(modelIDs: [String]) async {
        refreshGeneration &+= 1
        let generation = refreshGeneration
        let cacheDir = LocalmocoCore.defaultModelCacheDirectory

        let (nextStatuses, nextTotal, inspectError): ([String: LocalmocoCore.ModelCacheStatus], UInt64?, String?) =
            await Task.detached(priority: .utility) {
                var map: [String: LocalmocoCore.ModelCacheStatus] = [:]
                for id in modelIDs {
                    map[id] = LocalmocoCore.modelCacheStatus(modelID: id, cacheDir: cacheDir)
                }
                do {
                    let total = try LocalmocoCore.totalModelCacheBytes(cacheDir: cacheDir)
                    return (map, total, nil)
                } catch {
                    return (map, nil, error.localizedDescription)
                }
            }.value

        // Ignore stale snapshots if a newer refresh (e.g. triggered by Remove) has already started.
        guard generation == refreshGeneration else { return }
        statuses = nextStatuses
        totalCacheBytes = nextTotal
        if let inspectError {
            lastErrorMessage = inspectError
        }
    }

    func download(modelID: String, allModelIDs: [String]) async {
        guard !busyModelIDs.contains(modelID),
              downloadProgress[modelID] == nil,
              !verifyingModelIDs.contains(modelID)
        else { return }

        guard let info = LocalmocoCore.modelDownloadInfo(modelID: modelID) else {
            lastErrorMessage = "Model `\(modelID)` does not have a verified direct download yet."
            return
        }

        busyModelIDs.insert(modelID)
        cancelledModelIDs.remove(modelID)
        downloadProgress[modelID] = 0.0
        lastErrorMessage = nil

        defer {
            busyModelIDs.remove(modelID)
            downloadProgress.removeValue(forKey: modelID)
            verifyingModelIDs.remove(modelID)
            activeDownloadHandles.removeValue(forKey: modelID)
            cancelledModelIDs.remove(modelID)
        }

        var installed = false
        var lastFailure: Error?
        let cacheDir = LocalmocoCore.defaultModelCacheDirectory
        let expectedSHA = info.sha256

        for url in info.urls {
            if cancelledModelIDs.contains(modelID) || Task.isCancelled {
                lastFailure = nil
                break
            }
            verifyingModelIDs.remove(modelID)
            downloadProgress[modelID] = 0.0
            let handle = StreamingDownloadHandle()
            activeDownloadHandles[modelID] = handle

            let tempFile: URL
            do {
                tempFile = try await handle.download(from: url) { [weak self] fraction in
                    Task { @MainActor [weak self] in
                        guard let self, self.downloadProgress[modelID] != nil else { return }
                        self.downloadProgress[modelID] = fraction
                    }
                }
            } catch {
                if cancelledModelIDs.contains(modelID) || isCancellationError(error) {
                    lastFailure = nil
                    break
                }
                lastFailure = error
                // Stop fallback on local temporary-volume / staging errors (e.g. out of disk space,
                // read-only volume, or FileManager.moveItem failure) so we don't waste another
                // full transfer on the same volume or mask the original disk error.
                if isLocalFileSystemError(error) {
                    break
                }
                continue
            }

            defer {
                try? FileManager.default.removeItem(at: tempFile)
            }

            // Honor late Cancel clicks that arrived right as the transfer finished, before verification.
            if cancelledModelIDs.contains(modelID) || Task.isCancelled {
                lastFailure = nil
                break
            }

            downloadProgress.removeValue(forKey: modelID)
            verifyingModelIDs.insert(modelID)

            do {
                try await Task.detached(priority: .userInitiated) {
                    try LocalmocoCore.installModelFile(
                        modelID: modelID,
                        sourceFilePath: tempFile.path,
                        expectedSHA256: expectedSHA,
                        cacheDir: cacheDir
                    )
                }.value
                installed = true
                lastFailure = nil
                break
            } catch {
                verifyingModelIDs.remove(modelID)
                lastFailure = error
                // Only fall back to the next candidate URL on a checksum mismatch (e.g. stale
                // mirror). Local cache I/O or permission errors would fail identically for every
                // URL, so surface them immediately without re-downloading.
                if case .checksumMismatch = error as? LocalmocoCore.ModelStoreError {
                    continue
                }
                break
            }
        }

        if !installed, let lastFailure {
            lastErrorMessage = "Failed to install \(modelID): \(lastFailure.localizedDescription)"
        }

        await refresh(modelIDs: allModelIDs)
    }

    func cancelDownload(modelID: String) {
        cancelledModelIDs.insert(modelID)
        activeDownloadHandles[modelID]?.cancel()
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

    private func isCancellationError(_ error: Error) -> Bool {
        if error is CancellationError { return true }
        let nsError = error as NSError
        return nsError.domain == NSURLErrorDomain && nsError.code == NSURLErrorCancelled
    }

    private func isLocalFileSystemError(_ error: Error) -> Bool {
        if case .localStaging = error as? StreamingDownloadError {
            return true
        }
        let nsError = error as NSError
        switch nsError.domain {
        case NSURLErrorDomain:
            switch nsError.code {
            case NSURLErrorCannotCreateFile,
                 NSURLErrorCannotOpenFile,
                 NSURLErrorCannotCloseFile,
                 NSURLErrorCannotWriteToFile,
                 NSURLErrorCannotRemoveFile,
                 NSURLErrorCannotMoveFile,
                 NSURLErrorNoPermissionsToReadFile:
                return true
            default:
                break
            }
        case NSCocoaErrorDomain:
            switch nsError.code {
            case NSFileWriteUnknownError,
                 NSFileWriteNoPermissionError,
                 NSFileWriteInvalidFileNameError,
                 NSFileWriteFileExistsError,
                 NSFileWriteInapplicableStringEncodingError,
                 NSFileWriteUnsupportedSchemeError,
                 NSFileWriteOutOfSpaceError,
                 NSFileWriteVolumeReadOnlyError,
                 NSFileNoSuchFileError,
                 NSFileReadNoPermissionError:
                return true
            default:
                break
            }
        case NSPOSIXErrorDomain:
            switch Int32(nsError.code) {
            case ENOSPC, EDQUOT, EROFS, EACCES, EPERM, EIO, EXDEV, ENAMETOOLONG, EMFILE, ENFILE:
                return true
            default:
                break
            }
        default:
            break
        }
        if let underlying = nsError.userInfo[NSUnderlyingErrorKey] as? Error {
            return isLocalFileSystemError(underlying)
        }
        return false
    }
}

private enum StreamingDownloadError: LocalizedError {
    case httpStatus(Int)
    case missingFile
    case localStaging(Error)

    var errorDescription: String? {
        switch self {
        case let .httpStatus(code):
            "Server returned HTTP \(code)"
        case .missingFile:
            "Downloaded file was unavailable"
        case let .localStaging(underlying):
            "Could not stage downloaded file locally: \(underlying.localizedDescription)"
        }
    }
}

/// Streams a single HTTPS model artifact directly to a temporary file on disk without buffering
/// hundreds of megabytes in memory, while reporting progress and supporting instant cancellation.
private final class StreamingDownloadHandle: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private var session: URLSession?
    private var task: URLSessionDownloadTask?
    private var continuation: CheckedContinuation<URL, Error>?
    private var onProgress: (@Sendable (Double) -> Void)?
    private var completedTempURL: URL?
    private var cancelled = false

    func download(
        from url: URL,
        onProgress: @escaping @Sendable (Double) -> Void
    ) async throws -> URL {
        try await withCheckedThrowingContinuation { continuation in
            lock.lock()
            if cancelled {
                lock.unlock()
                continuation.resume(throwing: CancellationError())
                return
            }
            self.continuation = continuation
            self.onProgress = onProgress
            let config = URLSessionConfiguration.ephemeral
            config.waitsForConnectivity = false
            config.timeoutIntervalForRequest = 30
            config.timeoutIntervalForResource = 3600
            let session = URLSession(configuration: config, delegate: self, delegateQueue: nil)
            let task = session.downloadTask(with: url)
            self.session = session
            self.task = task
            lock.unlock()
            task.resume()
        }
    }

    func cancel() {
        lock.lock()
        cancelled = true
        let activeTask = task
        lock.unlock()
        activeTask?.cancel()
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        guard totalBytesExpectedToWrite > 0 else { return }
        let fraction = min(max(Double(totalBytesWritten) / Double(totalBytesExpectedToWrite), 0.0), 1.0)
        lock.lock()
        let callback = onProgress
        lock.unlock()
        callback?(fraction)
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        if let http = downloadTask.response as? HTTPURLResponse,
           !(200 ..< 300).contains(http.statusCode)
        {
            finish(with: .failure(StreamingDownloadError.httpStatus(http.statusCode)))
            return
        }

        let destination = FileManager.default.temporaryDirectory
            .appendingPathComponent("localmoco-dl-\(UUID().uuidString).bin")
        do {
            try FileManager.default.moveItem(at: location, to: destination)
            lock.lock()
            completedTempURL = destination
            lock.unlock()
        } catch {
            finish(with: .failure(StreamingDownloadError.localStaging(error)))
        }
    }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        didCompleteWithError error: Error?
    ) {
        if let error {
            lock.lock()
            let leftover = completedTempURL
            completedTempURL = nil
            lock.unlock()
            if let leftover {
                try? FileManager.default.removeItem(at: leftover)
            }
            finish(with: .failure(error))
            return
        }

        lock.lock()
        let resultURL = completedTempURL
        completedTempURL = nil
        lock.unlock()

        if let resultURL {
            finish(with: .success(resultURL))
        } else {
            finish(with: .failure(StreamingDownloadError.missingFile))
        }
    }

    private func finish(with result: Result<URL, Error>) {
        lock.lock()
        let cont = continuation
        continuation = nil
        onProgress = nil
        let activeSession = session
        session = nil
        task = nil
        lock.unlock()

        activeSession?.finishTasksAndInvalidate()
        cont?.resume(with: result)
    }
}
