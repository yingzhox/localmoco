import Darwin
import Foundation
import Security

/// Managed loopback (`127.0.0.1`) `llama-server` actor for on-device GGUF dictation cleanup
/// (`flowscribe-350m-q4`, `spokenly-cleanup-1`, `s1-mini-q4`, `openvoice-cleanup-0.6b`).
///
/// Security & lifecycle invariants:
/// - Verifies via macOS `libproc` (`proc_pidinfo` / `proc_pidfdinfo`) that our exact spawned child
///   PID owns the `127.0.0.1:<port>` TCP `LISTEN` socket *before* sending any bearer token or
///   dictation prompt, and rejects all HTTP redirects.
/// - Authenticates every loopback request with a per-process 256-bit random `LLAMA_API_KEY`
///   passed via process environment (not CLI args).
/// - Runs full SHA-256 verification only on cold start / model change (never on the warm path).
/// - Falls back to deterministic rules if a completion is truncated or hits `stop_type == "limit"`.
/// - Atomically couples child launch with `terminateSynchronously()` so `applicationWillTerminate`
///   cannot race with a cold-start launch.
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

    private struct PendingStartup {
        let attemptID: UUID
        let modelID: String
        let modelPath: String
        let task: Task<ReadyWorker?, Never>
    }

    /// Lock-protected child process registry that closes permanently on final app shutdown so
    /// no concurrent cold-start launch can outlive `applicationWillTerminate`.
    private final class ProcessRegistry: @unchecked Sendable {
        private let lock = NSLock()
        private var isShutDown = false
        private var processes: [UUID: Process] = [:]

        /// Atomically checks shutdown state, spawns `process`, and registers it under `lock`.
        func launchAndRegister(id: UUID, process: Process) -> Bool {
            lock.lock()
            defer { lock.unlock() }
            guard !isShutDown else { return false }
            do {
                try process.run()
            } catch {
                return false
            }
            processes[id] = process
            return true
        }

        func terminateAndRemove(id: UUID) {
            lock.lock()
            let proc = processes.removeValue(forKey: id)
            lock.unlock()
            if let proc, proc.isRunning {
                proc.terminate()
            }
        }

        func terminateAll(closePermanently: Bool) {
            lock.lock()
            if closePermanently {
                isShutDown = true
            }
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
    private var pendingStartup: PendingStartup?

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
        processRegistry.terminateAll(closePermanently: true)
        urlSession.invalidateAndCancel()
    }

    /// Permanently closes the registry and synchronously terminates any active or starting
    /// `llama-server` child process. Safe to invoke directly from `applicationWillTerminate`.
    nonisolated func terminateSynchronously() {
        processRegistry.terminateAll(closePermanently: true)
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

        // Re-verify the exact child PID still owns `127.0.0.1:<port>` before transmitting text.
        guard worker.process.isRunning,
              Self.isChildProcessListening(
                  pid: worker.process.processIdentifier,
                  onLoopbackPort: worker.port
              )
        else {
            teardownWorker(id: worker.id)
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
    /// buffers and `mmap` pages (`<40 MB` idle RAM target). Keeps the registry open for future runs.
    func unload() {
        pendingStartup?.task.cancel()
        pendingStartup = nil
        if let worker = readyWorker {
            processRegistry.terminateAndRemove(id: worker.id)
            readyWorker = nil
        }
        processRegistry.terminateAll(closePermanently: false)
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

        let attemptID = UUID()
        let startupTask = Task<ReadyWorker?, Never> { [weak self] in
            guard let self else { return nil }
            return await self.startAndVerifyWorker(
                modelID: modelID,
                modelPath: modelPath,
                cacheDir: cacheDir
            )
        }
        pendingStartup = PendingStartup(
            attemptID: attemptID,
            modelID: modelID,
            modelPath: modelPath,
            task: startupTask
        )

        let started = await startupTask.value
        // Only publish if this exact attempt still owns `pendingStartup`; otherwise tear down the
        // superseded child immediately so it cannot overwrite a newer model or leak resident RAM.
        guard pendingStartup?.attemptID == attemptID else {
            if let started {
                processRegistry.terminateAndRemove(id: started.id)
            }
            return nil
        }
        pendingStartup = nil

        guard let started, started.process.isRunning, !Task.isCancelled else {
            if let started {
                processRegistry.terminateAndRemove(id: started.id)
            }
            return nil
        }

        readyWorker = started
        return started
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

        // Launch and register atomically under `ProcessRegistry`'s lock so `terminateSynchronously()`
        // during app quit cannot race past a newly spawned child.
        guard processRegistry.launchAndRegister(id: workerID, process: proc) else {
            return nil
        }

        guard let healthURL = URL(string: "http://127.0.0.1:\(port)/health") else {
            processRegistry.terminateAndRemove(id: workerID)
            return nil
        }

        let childPID = proc.processIdentifier
        let deadline = Date().addingTimeInterval(6.0)
        while Date() < deadline {
            guard proc.isRunning, !Task.isCancelled else {
                processRegistry.terminateAndRemove(id: workerID)
                return nil
            }
            // Wait until the macOS kernel confirms our exact child PID owns `127.0.0.1:<port>`
            // in TCP LISTEN state BEFORE sending any bearer token or HTTP request.
            if Self.isChildProcessListening(pid: childPID, onLoopbackPort: port) {
                var healthReq = URLRequest(url: healthURL)
                healthReq.httpMethod = "GET"
                healthReq.timeoutInterval = 0.25
                healthReq.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")

                if let (_, resp) = try? await urlSession.data(for: healthReq),
                   let http = resp as? HTTPURLResponse,
                   http.statusCode == 200,
                   proc.isRunning,
                   !Task.isCancelled,
                   Self.isChildProcessListening(pid: childPID, onLoopbackPort: port)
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

    /// Queries the macOS kernel (`proc_pidinfo` + `proc_pidfdinfo`) to verify that `pid` owns a
    /// TCP `LISTEN` socket bound specifically to `127.0.0.1:<port>`.
    private static func isChildProcessListening(pid: pid_t, onLoopbackPort port: UInt16) -> Bool {
        let bufferSize = proc_pidinfo(pid, PROC_PIDLISTFDS, 0, nil, 0)
        guard bufferSize > 0 else { return false }

        let fdInfoStride = MemoryLayout<proc_fdinfo>.stride
        let count = Int(bufferSize) / fdInfoStride
        var fdInfos = [proc_fdinfo](repeating: proc_fdinfo(), count: count)
        let filledBytes = fdInfos.withUnsafeMutableBytes { rawBuf in
            proc_pidinfo(pid, PROC_PIDLISTFDS, 0, rawBuf.baseAddress, Int32(rawBuf.count))
        }
        guard filledBytes > 0 else { return false }

        let filledCount = Int(filledBytes) / fdInfoStride
        let loopbackIPv4 = inet_addr("127.0.0.1")

        for idx in 0 ..< filledCount {
            let info = fdInfos[idx]
            guard info.proc_fdtype == UInt32(PROX_FDTYPE_SOCKET) else { continue }

            var sockInfo = socket_fdinfo()
            let sockSize = Int32(MemoryLayout<socket_fdinfo>.size)
            let readBytes = proc_pidfdinfo(
                pid,
                info.proc_fd,
                PROC_PIDFDSOCKETINFO,
                &sockInfo,
                sockSize
            )
            guard readBytes == sockSize else { continue }

            let psi = sockInfo.psi
            guard psi.soi_family == AF_INET,
                  psi.soi_kind == SOCKINFO_TCP,
                  psi.soi_proto.pri_tcp.tcpsi_state == TSI_S_LISTEN
            else {
                continue
            }

            let tcpIn = psi.soi_proto.pri_tcp.tcpsi_ini
            let localPort = UInt16(bigEndian: UInt16(truncatingIfNeeded: tcpIn.insi_lport))
            let localAddr = tcpIn.insi_laddr.ina_46.i46a_addr4.s_addr
            if localPort == port && localAddr == loopbackIPv4 {
                return true
            }
        }
        return false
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
