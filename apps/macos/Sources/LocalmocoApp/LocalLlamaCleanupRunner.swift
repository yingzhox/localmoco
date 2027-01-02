import Darwin
import Foundation
import Security

/// Managed loopback (`127.0.0.1`) `llama-server` actor for on-device GGUF dictation cleanup
/// (`flowscribe-350m-q4`, `spokenly-cleanup-1`, `s1-mini-q4`, `openvoice-cleanup-0.6b`).
///
/// Security & lifecycle invariants:
/// - Connects directly over a loopback TCP socket and verifies via macOS `libproc`
///   (`proc_pidinfo` / `proc_pidfdinfo`) that our exact spawned child PID owns the *established*
///   peer socket for this connection's 4-tuple `(127.0.0.1:localPort <-> 127.0.0.1:serverPort)`
///   *after* `connect()` and *before* writing a single byte of the bearer token or transcript.
/// - Authenticates every request with a per-process 256-bit random `LLAMA_API_KEY` passed via
///   process environment (never CLI args) and never follows HTTP redirects.
/// - Runs full SHA-256 verification only on cold start / model change (never on the warm path).
/// - Falls back to deterministic rules if a completion is truncated or hits `stop_type == "limit"`.
/// - Holds `ProcessRegistry`'s lock across both launch/registration and `SIGTERM` signalling so
///   `terminateSynchronously()` during `applicationWillTerminate` cannot miss any child process.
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

    private struct ReadyWorker: Sendable {
        let id: UUID
        let modelID: String
        let modelPath: String
        let fingerprint: FileFingerprint
        let port: UInt16
        let apiKey: String
        let pid: pid_t
        let process: Process
    }

    private struct PendingStartup {
        let attemptID: UUID
        let modelID: String
        let modelPath: String
        let task: Task<ReadyWorker?, Never>
    }

    private struct VerifiedHTTPResponse: Sendable {
        let statusCode: Int
        let body: Data
    }

    /// Lock-protected file descriptor handle allowing Swift `withTaskCancellationHandler` to wake
    /// a blocking `connect`/`send`/`recv` immediately via `shutdown(fd, SHUT_RDWR)` without
    /// racing `close(fd)` or terminating the shared `llama-server` worker.
    private final class CancelableSocket: @unchecked Sendable {
        private let lock = NSLock()
        private var fd: Int32 = -1
        private var cancelled = false

        func attach(_ fd: Int32) -> Bool {
            lock.lock()
            defer { lock.unlock() }
            if cancelled {
                return false
            }
            self.fd = fd
            return true
        }

        func detach() {
            lock.lock()
            fd = -1
            lock.unlock()
        }

        var isCancelled: Bool {
            lock.lock()
            defer { lock.unlock() }
            return cancelled
        }

        func cancel() {
            lock.lock()
            defer { lock.unlock() }
            cancelled = true
            if fd >= 0 {
                _ = Darwin.shutdown(fd, SHUT_RDWR)
            }
        }
    }

    /// Lock-protected child process registry that closes permanently on final app shutdown and
    /// sends `SIGTERM` while holding the lock so no child can escape `applicationWillTerminate`.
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

        /// Sends `SIGTERM` under `lock` before removing the entry so a concurrent
        /// `terminateAll(closePermanently: true)` cannot observe an empty map pre-signal.
        func terminateAndRemove(id: UUID) {
            lock.lock()
            defer { lock.unlock() }
            if let proc = processes[id], proc.isRunning {
                proc.terminate()
            }
            processes.removeValue(forKey: id)
        }

        func terminateAll(closePermanently: Bool) {
            lock.lock()
            defer { lock.unlock() }
            if closePermanently {
                isShutDown = true
            }
            for proc in processes.values where proc.isRunning {
                proc.terminate()
            }
            processes.removeAll()
        }
    }

    private let processRegistry = ProcessRegistry()
    private var readyWorker: ReadyWorker?
    private var pendingStartup: PendingStartup?

    init() {}

    deinit {
        processRegistry.terminateAll(closePermanently: true)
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

        // Check *this caller's* cancellation after shared startup without killing a healthy
        // worker that another concurrent dictation may now be using.
        guard !Task.isCancelled, worker.process.isRunning else {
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
            let bodyData = jsonBody.data(using: .utf8)
        else {
            return nil
        }

        let socketHandle = CancelableSocket()
        let response = await withTaskCancellationHandler {
            await Task.detached(priority: .userInitiated) {
                Self.sendPeerVerifiedLoopbackHTTP(
                    method: "POST",
                    path: "/completion",
                    port: worker.port,
                    expectedPeerPID: worker.pid,
                    apiKey: worker.apiKey,
                    body: bodyData,
                    timeoutSeconds: 3,
                    cancelHandle: socketHandle
                )
            }.value
        } onCancel: {
            socketHandle.cancel()
        }

        guard let response else {
            if !worker.process.isRunning {
                teardownWorker(id: worker.id)
            }
            return nil
        }
        guard (200 ..< 300).contains(response.statusCode),
              let decoded = try? JSONDecoder().decode(CompletionResponse.self, from: response.body)
        else {
            return nil
        }
        // Fall back to deterministic rules if generation hit the token cap or truncated input.
        if decoded.stopType == "limit" || decoded.stoppedLimit == true || decoded.truncated == true {
            return nil
        }
        guard let rawContent = decoded.content else { return nil }
        return LocalmocoCore.sanitizeLLMOutput(rawContent)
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
        // Run startup and publication inside an unstructured Task owned by `pendingStartup`, so
        // cancelling one waiting caller never tears down a shared worker needed by another caller.
        let startupTask = Task<ReadyWorker?, Never> { [weak self] in
            guard let self else { return nil }
            let started = await self.startAndVerifyWorker(
                modelID: modelID,
                modelPath: modelPath,
                cacheDir: cacheDir
            )
            return await self.publishStartupResult(attemptID: attemptID, started: started)
        }
        pendingStartup = PendingStartup(
            attemptID: attemptID,
            modelID: modelID,
            modelPath: modelPath,
            task: startupTask
        )

        return await startupTask.value
    }

    /// Publishes `started` ONLY if `attemptID` still owns `pendingStartup`; otherwise tears down
    /// the superseded child immediately so it cannot overwrite a newer model or leak resident RAM.
    private func publishStartupResult(attemptID: UUID, started: ReadyWorker?) -> ReadyWorker? {
        guard pendingStartup?.attemptID == attemptID else {
            if let started {
                processRegistry.terminateAndRemove(id: started.id)
            }
            return nil
        }
        pendingStartup = nil

        guard let started, started.process.isRunning else {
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

        let childPID = proc.processIdentifier
        let deadline = Date().addingTimeInterval(6.0)
        while Date() < deadline {
            guard proc.isRunning, !Task.isCancelled else {
                processRegistry.terminateAndRemove(id: workerID)
                return nil
            }
            // Perform a peer-verified connected HTTP health probe: the connected TCP 4-tuple is
            // checked against `childPID` in the macOS kernel *before* writing the bearer token.
            let healthSocket = CancelableSocket()
            let healthResp = await withTaskCancellationHandler {
                await Task.detached(priority: .userInitiated) {
                    Self.sendPeerVerifiedLoopbackHTTP(
                        method: "GET",
                        path: "/health",
                        port: port,
                        expectedPeerPID: childPID,
                        apiKey: apiKey,
                        body: nil,
                        timeoutSeconds: 1,
                        cancelHandle: healthSocket
                    )
                }.value
            } onCancel: {
                healthSocket.cancel()
            }

            if let healthResp,
               healthResp.statusCode == 200,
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
                    pid: childPID,
                    process: proc
                )
            }
            try? await Task.sleep(for: .milliseconds(40))
        }

        // Only tear down this startup attempt's own process (never a replacement worker).
        processRegistry.terminateAndRemove(id: workerID)
        return nil
    }

    /// Opens a direct loopback TCP connection to `127.0.0.1:<port>`, verifies via macOS `libproc`
    /// that `expectedPeerPID` owns the established server-side socket for this exact TCP 4-tuple
    /// *before* sending any headers/bearer token/body, and reads a single HTTP/1.1 response
    /// without following redirects.
    private static func sendPeerVerifiedLoopbackHTTP(
        method: String,
        path: String,
        port: UInt16,
        expectedPeerPID: pid_t,
        apiKey: String,
        body: Data?,
        timeoutSeconds: Int,
        cancelHandle: CancelableSocket
    ) -> VerifiedHTTPResponse? {
        guard !cancelHandle.isCancelled else { return nil }
        let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { return nil }
        guard cancelHandle.attach(fd) else {
            Darwin.close(fd)
            return nil
        }
        defer {
            cancelHandle.detach()
            Darwin.close(fd)
        }

        // Prevent SIGPIPE if the child exits mid-write.
        var noSigPipe: Int32 = 1
        _ = Darwin.setsockopt(
            fd,
            SOL_SOCKET,
            SO_NOSIGPIPE,
            &noSigPipe,
            socklen_t(MemoryLayout<Int32>.size)
        )

        var timeout = timeval(tv_sec: timeoutSeconds, tv_usec: 0)
        _ = Darwin.setsockopt(
            fd,
            SOL_SOCKET,
            SO_RCVTIMEO,
            &timeout,
            socklen_t(MemoryLayout<timeval>.size)
        )
        _ = Darwin.setsockopt(
            fd,
            SOL_SOCKET,
            SO_SNDTIMEO,
            &timeout,
            socklen_t(MemoryLayout<timeval>.size)
        )

        var serverAddr = sockaddr_in()
        serverAddr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        serverAddr.sin_family = sa_family_t(AF_INET)
        serverAddr.sin_port = port.bigEndian
        serverAddr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))

        let connectResult = withUnsafePointer(to: &serverAddr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockPtr in
                Darwin.connect(fd, sockPtr, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard connectResult == 0 else { return nil }

        // Determine our client ephemeral port so we can verify the exact connected TCP 4-tuple.
        var localAddr = sockaddr_in()
        var localLen = socklen_t(MemoryLayout<sockaddr_in>.size)
        let sockNameRes = withUnsafeMutablePointer(to: &localAddr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockPtr in
                Darwin.getsockname(fd, sockPtr, &localLen)
            }
        }
        guard sockNameRes == 0 else { return nil }
        let clientLocalPort = UInt16(bigEndian: localAddr.sin_port)

        // Kernel-verified peer check AFTER `connect()` and BEFORE sending any sensitive bytes.
        // Wait briefly if `llama-server`'s accept loop hasn't dequeued the socket yet.
        var verified = false
        for _ in 0 ..< 10 {
            if cancelHandle.isCancelled { return nil }
            if isChildProcessPeerOfConnection(
                pid: expectedPeerPID,
                serverPort: port,
                clientPort: clientLocalPort
            ) {
                verified = true
                break
            }
            usleep(2_000)
        }
        guard verified, !cancelHandle.isCancelled else { return nil }

        let payload = body ?? Data()
        var header = "\(method) \(path) HTTP/1.1\r\n"
        header += "Host: 127.0.0.1:\(port)\r\n"
        header += "Authorization: Bearer \(apiKey)\r\n"
        header += "Connection: close\r\n"
        if body != nil {
            header += "Content-Type: application/json\r\n"
            header += "Content-Length: \(payload.count)\r\n"
        }
        header += "\r\n"

        var wireBytes = Data(header.utf8)
        wireBytes.append(payload)

        guard writeAll(fd: fd, data: wireBytes) else { return nil }
        guard let rawResponse = readAll(fd: fd, maxBytes: 1_048_576) else { return nil }
        return parseHTTPResponse(rawResponse)
    }

    /// Queries the macOS kernel (`proc_pidinfo` + `proc_pidfdinfo`) to confirm that `pid` owns
    /// the established TCP socket whose local endpoint is `127.0.0.1:<serverPort>` and whose
    /// foreign endpoint is `127.0.0.1:<clientPort>`.
    private static func isChildProcessPeerOfConnection(
        pid: pid_t,
        serverPort: UInt16,
        clientPort: UInt16
    ) -> Bool {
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
                  psi.soi_proto.pri_tcp.tcpsi_state == TSI_S_ESTABLISHED
            else {
                continue
            }

            let tcpIn = psi.soi_proto.pri_tcp.tcpsi_ini
            let peerLocalPort = UInt16(bigEndian: UInt16(truncatingIfNeeded: tcpIn.insi_lport))
            let peerForeignPort = UInt16(bigEndian: UInt16(truncatingIfNeeded: tcpIn.insi_fport))
            let peerLocalAddr = tcpIn.insi_laddr.ina_46.i46a_addr4.s_addr
            let peerForeignAddr = tcpIn.insi_faddr.ina_46.i46a_addr4.s_addr

            if peerLocalPort == serverPort
                && peerForeignPort == clientPort
                && peerLocalAddr == loopbackIPv4
                && peerForeignAddr == loopbackIPv4
            {
                return true
            }
        }
        return false
    }

    private static func writeAll(fd: Int32, data: Data) -> Bool {
        data.withUnsafeBytes { rawBuf in
            guard let base = rawBuf.baseAddress else { return true }
            var totalSent = 0
            while totalSent < rawBuf.count {
                let sent = Darwin.send(fd, base.advanced(by: totalSent), rawBuf.count - totalSent, 0)
                if sent <= 0 {
                    if errno == EINTR { continue }
                    return false
                }
                totalSent += sent
            }
            return true
        }
    }

    private static func readAll(fd: Int32, maxBytes: Int) -> Data? {
        var result = Data()
        var buffer = [UInt8](repeating: 0, count: 4096)
        while result.count < maxBytes {
            let received = Darwin.recv(fd, &buffer, buffer.count, 0)
            if received > 0 {
                result.append(buffer, count: received)
            } else if received == 0 {
                return result
            } else if errno == EINTR {
                continue
            } else {
                return nil
            }
        }
        return result
    }

    private static func parseHTTPResponse(_ raw: Data) -> VerifiedHTTPResponse? {
        let separator = Data([0x0D, 0x0A, 0x0D, 0x0A]) // \r\n\r\n
        guard let sepRange = raw.range(of: separator) else { return nil }
        let headerData = raw[..<sepRange.lowerBound]
        let bodySlice = raw[sepRange.upperBound...]

        guard let headerText = String(data: headerData, encoding: .utf8),
              let statusLine = headerText.split(separator: "\r\n", maxSplits: 1).first
        else {
            return nil
        }
        let parts = statusLine.split(separator: " ")
        guard parts.count >= 2, let statusCode = Int(parts[1]) else { return nil }

        let isChunked = headerText.lowercased().contains("transfer-encoding: chunked")
        let body = isChunked ? decodeChunkedBody(Data(bodySlice)) : Data(bodySlice)
        guard let body else { return nil }
        return VerifiedHTTPResponse(statusCode: statusCode, body: body)
    }

    private static func decodeChunkedBody(_ data: Data) -> Data? {
        var out = Data()
        var cursor = data.startIndex
        let crlf = Data([0x0D, 0x0A])

        while cursor < data.endIndex {
            guard let lineEnd = data.range(of: crlf, in: cursor ..< data.endIndex),
                  let sizeText = String(data: data[cursor ..< lineEnd.lowerBound], encoding: .ascii)
            else {
                return nil
            }
            let hexPart = sizeText.split(separator: ";", maxSplits: 1).first.map(String.init) ?? ""
            guard let chunkLen = Int(hexPart.trimmingCharacters(in: .whitespaces), radix: 16) else {
                return nil
            }
            cursor = lineEnd.upperBound
            if chunkLen == 0 {
                return out
            }
            guard cursor + chunkLen <= data.endIndex else { return nil }
            out.append(data[cursor ..< (cursor + chunkLen)])
            cursor += chunkLen
            guard cursor + 2 <= data.endIndex, data[cursor ..< (cursor + 2)] == crlf else {
                return nil
            }
            cursor += 2
        }
        return out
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
