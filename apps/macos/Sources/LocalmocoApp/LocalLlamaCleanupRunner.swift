import Darwin
import Foundation
import Security

/// Managed loopback (`127.0.0.1`) `llama-server` actor for on-device GGUF dictation cleanup
/// (`flowscribe-350m-q4`, `spokenly-cleanup-1`, `s1-mini-q4`, `openvoice-cleanup-0.6b`).
///
/// Security & lifecycle invariants:
/// - Authenticates every loopback request with a per-process 256-bit random `LLAMA_API_KEY`
///   passed via process environment (not CLI args) and rejects all HTTP redirects.
/// - Verifies peer identity via authenticated `/props` + unauthenticated `401` probe before
///   sending any dictation text.
/// - Runs full SHA-256 verification only on cold start / model change (never on the warm path).
/// - Falls back to deterministic rules if a completion is truncated or hits `stop_type == "limit"`.
/// - Provides `terminateSynchronously()` so `applicationWillTerminate` stops the child before exit.
actor LocalLlamaCleanupRunner {
    private struct CompletionResponse: Decodable {
        let content: String?
        let stopType: String?
        let stoppedLimit: Bool?
        let truncated: Bool?

        enum CodingKeys: String, CodingKey {
            case content
            case stopType = "stop_type"
            case stoppedLimit = "stopped_limit"
            case truncated
        }
    }

    private struct FileFingerprint: Equatable, Sendable {
        let size: UInt64
        let modifiedTime: Date
    }

    private struct ReadyWorker {
        let id: UUID
        let modelID: String
        let modelPath: String
        let fingerprint: FileFingerprint
        let port: UInt16
        let apiKey: String
        let process: Process
    }

    /// Lock-protected reference to any running child process so `terminateSynchronously()`
    /// can signal the child directly from `applicationWillTerminate` without awaiting the actor.
    private final class ProcessRegistry: @unchecked Sendable {
        private let lock = NSLock()
        private var processes: [UUID: Process] = [:]

        func register(id: UUID, process: Process) {
            lock.lock()
            processes[id] = process
            lock.unlock()
        }

        func terminateAndRemove(id: UUID) {
            lock.lock()
            let proc = processes.removeValue(forKey: id)
            lock.unlock()
            if let proc, proc.isRunning {
                proc.terminate()
            }
        }

        func terminateAll() {
            lock.lock()
            let all = Array(processes.values)
            processes.removeAll()
            lock.unlock()
            for proc in all where proc.isRunning {
                proc.terminate()
            }
        }
    }

    /// Rejects all HTTP redirects so loopback requests can never be redirected off `127.0.0.1`.
    private final class NoRedirectDelegate: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
        func urlSession(
            _ session: URLSession,
            task: URLSessionTask,
            willPerformHTTPRedirection response: HTTPURLResponse,
            newRequest request: URLRequest,
            completionHandler: @escaping (URLRequest?) -> Void
        ) {
            completionHandler(nil)
        }
    }

    private let processRegistry = ProcessRegistry()
    private let redirectDelegate = NoRedirectDelegate()
    private let urlSession: URLSession
    private var readyWorker: ReadyWorker?
    private var pendingStartup: (modelID: String, modelPath: String, task: Task<ReadyWorker?, Never>)?

    init() {
        let config = URLSessionConfiguration.ephemeral
        config.waitsForConnectivity = false
        config.timeoutIntervalForRequest = 3.0
        config.timeoutIntervalForResource = 5.0
        self.urlSession = URLSession(
            configuration: config,
            delegate: redirectDelegate,
            delegateQueue: nil
        )
    }

    deinit {
        processRegistry.terminateAll()
        urlSession.invalidateAndCancel()
    }

    /// Synchronously terminates any active or starting `llama-server` child process.
    /// Safe to invoke directly from `applicationWillTerminate` before AppKit exits.
    nonisolated func terminateSynchronously() {
        processRegistry.terminateAll()
    }

    /// Locates an executable `llama-server` binary on disk (env override, app bundle, or Homebrew).
    nonisolated static func findServerBinary() -> URL? {
        let fm = FileManager.default
        var candidates: [String] = []
        if let envPath = ProcessInfo.processInfo.environment["LOCALMOCO_LLAMA_SERVER_BIN"],
           !envPath.isEmpty
        {
            candidates.append(envPath)
        }
        if let bundled = Bundle.main.resourceURL?.appendingPathComponent("llama-server").path {
            candidates.append(bundled)
        }
        candidates.append("/opt/homebrew/bin/llama-server")
        candidates.append("/usr/local/bin/llama-server")

        for path in candidates where fm.isExecutableFile(atPath: path) {
            return URL(fileURLWithPath: path)
        }
        return nil
    }

    /// Cleans `rawText` using the installed GGUF model `modelID` when available.
    /// Returns `nil` when fast-path bypassed, `llama-server` is unavailable, the model is not
    /// installed, generation hits the token limit / truncates, or inference fails — allowing
    /// `DictationCoordinator` to fall back seamlessly to `RuleBasedCleanupEngine`.
    func clean(
        modelID: String,
        rawText: String,
        confidence: Float,
        context: LocalAppContext,
        vocabularyHints: [String],
        languageMode: LanguageModeOption,
        cacheDir: String = LocalmocoCore.defaultModelCacheDirectory
    ) async -> String? {
        guard modelID != "rules-only" else { return nil }
        if LocalmocoCore.shouldBypassCleanupLLM(
            rawText: rawText,
            confidence: confidence,
            languageMode: languageMode
        ) {
            return nil
        }

        let modelPath = URL(fileURLWithPath: cacheDir, isDirectory: true)
            .appendingPathComponent(modelID, isDirectory: true)
            .appendingPathComponent("model.bin")
            .path

        guard let worker = await ensureWorkerReady(
            modelID: modelID,
            modelPath: modelPath,
            cacheDir: cacheDir
        ) else {
            return nil
        }

        guard let jsonBody = LocalmocoCore.buildLlamaCompletionRequest(
            modelID: modelID,
            rawText: rawText,
            context: context,
            vocabularyHints: vocabularyHints,
            languageMode: languageMode,
            maxTokens: 160
        ),
            let bodyData = jsonBody.data(using: .utf8),
            let url = URL(string: "http://127.0.0.1:\(worker.port)/completion")
        else {
            return nil
        }

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("Bearer \(worker.apiKey)", forHTTPHeaderField: "Authorization")
        request.httpBody = bodyData

        do {
            let (data, response) = try await urlSession.data(for: request)
            guard let http = response as? HTTPURLResponse,
                  (200 ..< 300).contains(http.statusCode)
            else {
                return nil
            }
            let decoded = try JSONDecoder().decode(CompletionResponse.self, from: data)
            // Fall back to deterministic rules if generation hit the token cap or truncated input.
            if decoded.stopType == "limit" || decoded.stoppedLimit == true || decoded.truncated == true {
                return nil
            }
            guard let rawContent = decoded.content else { return nil }
            return LocalmocoCore.sanitizeLLMOutput(rawContent)
        } catch {
            if !worker.process.isRunning {
                teardownWorker(id: worker.id)
            }
            return nil
        }
    }

    /// Terminates the resident `llama-server` worker so macOS immediately reclaims all Metal GPU
    /// buffers and `mmap` pages (`<40 MB` idle RAM target).
    func unload() {
        pendingStartup?.task.cancel()
        pendingStartup = nil
        if let worker = readyWorker {
            processRegistry.terminateAndRemove(id: worker.id)
            readyWorker = nil
        }
        processRegistry.terminateAll()
    }

    private func teardownWorker(id: UUID) {
        processRegistry.terminateAndRemove(id: id)
        if readyWorker?.id == id {
            readyWorker = nil
        }
    }

    private func ensureWorkerReady(
        modelID: String,
        modelPath: String,
        cacheDir: String
    ) async -> ReadyWorker? {
        // Warm path: cheap stat() fingerprint check (<0.05 ms) avoids re-hashing 223–639 MB on every dictation.
        if let current = readyWorker,
           current.modelID == modelID,
           current.modelPath == modelPath,
           current.process.isRunning,
           let liveFingerprint = Self.fileFingerprint(atPath: modelPath),
           liveFingerprint == current.fingerprint
        {
            return current
        }

        // Share an in-flight startup for the same model so concurrent dictations wait together.
        if let pending = pendingStartup,
           pending.modelID == modelID,
           pending.modelPath == modelPath
        {
            return await pending.task.value
        }

        // Switching models or recovering from a replaced/dead worker: cancel any stale startup first.
        pendingStartup?.task.cancel()
        pendingStartup = nil
        if let old = readyWorker {
            teardownWorker(id: old.id)
        }

        let startupTask = Task<ReadyWorker?, Never> { [weak self] in
            guard let self else { return nil }
            return await self.startAndVerifyWorker(
                modelID: modelID,
                modelPath: modelPath,
                cacheDir: cacheDir
            )
        }
        pendingStartup = (modelID: modelID, modelPath: modelPath, task: startupTask)

        let started = await startupTask.value
        if pendingStartup?.modelID == modelID && pendingStartup?.modelPath == modelPath {
            pendingStartup = nil
        }
        if let started, started.process.isRunning {
            readyWorker = started
            return started
        }
        return nil
    }

    private func startAndVerifyWorker(
        modelID: String,
        modelPath: String,
        cacheDir: String
    ) async -> ReadyWorker? {
        // Cold-start SHA-256 verification runs off the warm path before spawning llama-server.
        let status = await Task.detached(priority: .userInitiated) {
            LocalmocoCore.modelCacheStatus(modelID: modelID, cacheDir: cacheDir)
        }.value
        guard !Task.isCancelled, case .installed = status else {
            return nil
        }

        guard let fingerprint = Self.fileFingerprint(atPath: modelPath),
              let binaryURL = Self.findServerBinary(),
              let port = Self.allocateLoopbackPort(),
              let apiKey = Self.generateRandomAPIKey()
        else {
            return nil
        }

        let workerID = UUID()
        let proc = Process()
        proc.executableURL = binaryURL
        // Matches `RuntimeMemoryConfig::default()` verified on Apple Silicon (`docs/benchmarks.md`).
        proc.arguments = [
            "--model", modelPath,
            "--host", "127.0.0.1",
            "--port", String(port),
            "--ctx-size", "512",
            "--n-gpu-layers", "99",
            "--threads", "4",
            "--cache-type-k", "q8_0",
            "--cache-type-v", "q8_0",
            "--flash-attn", "on",
            "--no-webui",
            "--log-disable",
        ]
        var env = ProcessInfo.processInfo.environment
        env["LLAMA_API_KEY"] = apiKey
        proc.environment = env
        proc.standardInput = FileHandle.nullDevice
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice

        do {
            try proc.run()
        } catch {
            return nil
        }
        processRegistry.register(id: workerID, process: proc)

        guard let healthURL = URL(string: "http://127.0.0.1:\(port)/health"),
              let propsURL = URL(string: "http://127.0.0.1:\(port)/props")
        else {
            processRegistry.terminateAndRemove(id: workerID)
            return nil
        }

        let deadline = Date().addingTimeInterval(6.0)
        while Date() < deadline {
            guard proc.isRunning, !Task.isCancelled else {
                processRegistry.terminateAndRemove(id: workerID)
                return nil
            }
            var healthReq = URLRequest(url: healthURL)
            healthReq.httpMethod = "GET"
            healthReq.timeoutInterval = 0.25
            healthReq.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")

            if let (_, resp) = try? await urlSession.data(for: healthReq),
               let http = resp as? HTTPURLResponse,
               http.statusCode == 200
            {
                // Verify peer identity: an unauthenticated `/props` must be rejected with 401
                // and an authenticated `/props` with our random 256-bit key must return 200.
                if await verifyWorkerIdentity(propsURL: propsURL, apiKey: apiKey),
                   proc.isRunning,
                   !Task.isCancelled
                {
                    return ReadyWorker(
                        id: workerID,
                        modelID: modelID,
                        modelPath: modelPath,
                        fingerprint: fingerprint,
                        port: port,
                        apiKey: apiKey,
                        process: proc
                    )
                }
            }
            try? await Task.sleep(for: .milliseconds(40))
        }

        // Only tear down this startup attempt's own process (never a replacement worker).
        processRegistry.terminateAndRemove(id: workerID)
        return nil
    }

    private func verifyWorkerIdentity(propsURL: URL, apiKey: String) async -> Bool {
        var unauthReq = URLRequest(url: propsURL)
        unauthReq.httpMethod = "GET"
        unauthReq.timeoutInterval = 0.5
        guard let (_, unauthResp) = try? await urlSession.data(for: unauthReq),
              let unauthHTTP = unauthResp as? HTTPURLResponse,
              unauthHTTP.statusCode == 401
        else {
            return false
        }

        var authReq = URLRequest(url: propsURL)
        authReq.httpMethod = "GET"
        authReq.timeoutInterval = 0.5
        authReq.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        guard let (_, authResp) = try? await urlSession.data(for: authReq),
              let authHTTP = authResp as? HTTPURLResponse,
              authHTTP.statusCode == 200
        else {
            return false
        }
        return true
    }

    private static func fileFingerprint(atPath path: String) -> FileFingerprint? {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: path),
              let size = attrs[.size] as? NSNumber,
              let modDate = attrs[.modificationDate] as? Date
        else {
            return nil
        }
        return FileFingerprint(size: size.uint64Value, modifiedTime: modDate)
    }

    private static func generateRandomAPIKey() -> String? {
        var bytes = [UInt8](repeating: 0, count: 32)
        let status = SecRandomCopyBytes(kSecRandomDefault, bytes.count, &bytes)
        guard status == errSecSuccess else { return nil }
        return bytes.map { String(format: "%02x", $0) }.joined()
    }

    private static func allocateLoopbackPort() -> UInt16? {
        let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { return nil }
        defer { Darwin.close(fd) }

        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = 0
        addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))

        let bindResult = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockPtr in
                Darwin.bind(fd, sockPtr, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bindResult == 0 else { return nil }

        var boundAddr = sockaddr_in()
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        let nameResult = withUnsafeMutablePointer(to: &boundAddr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockPtr in
                Darwin.getsockname(fd, sockPtr, &len)
            }
        }
        guard nameResult == 0 else { return nil }
        return UInt16(bigEndian: boundAddr.sin_port)
    }
}
