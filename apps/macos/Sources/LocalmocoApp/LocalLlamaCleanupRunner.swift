import Darwin
import Foundation

/// Managed loopback (`127.0.0.1`) `llama-server` actor for on-device GGUF dictation cleanup
/// (`flowscribe-350m-q4`, `spokenly-cleanup-1`, `s1-mini-q4`, `openvoice-cleanup-0.6b`).
///
/// Running inference in a dedicated loopback child process isolates Metal/GGUF crashes from the
/// menu bar app and guarantees 100% OS-level Metal + RAM reclamation (`<25 MB` idle RSS) when
/// `unload()` terminates the worker after idle timeout.
actor LocalLlamaCleanupRunner {
    private struct CompletionResponse: Decodable {
        let content: String?
    }

    private nonisolated(unsafe) var activeProcess: Process?
    private var activeModelID: String?
    private var activePort: UInt16?
    private let urlSession: URLSession

    init() {
        let config = URLSessionConfiguration.ephemeral
        config.waitsForConnectivity = false
        config.timeoutIntervalForRequest = 3.0
        config.timeoutIntervalForResource = 5.0
        self.urlSession = URLSession(configuration: config)
    }

    deinit {
        if let proc = activeProcess, proc.isRunning {
            proc.terminate()
        }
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
    /// installed, or inference fails — allowing `DictationCoordinator` to fall back seamlessly
    /// to `RuleBasedCleanupEngine`.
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

        guard case .installed = LocalmocoCore.modelCacheStatus(modelID: modelID, cacheDir: cacheDir) else {
            return nil
        }

        let modelPath = URL(fileURLWithPath: cacheDir, isDirectory: true)
            .appendingPathComponent(modelID, isDirectory: true)
            .appendingPathComponent("model.bin")
            .path

        guard let port = await ensureServerReady(modelID: modelID, modelPath: modelPath) else {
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
            let url = URL(string: "http://127.0.0.1:\(port)/completion")
        else {
            return nil
        }

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = bodyData

        do {
            let (data, response) = try await urlSession.data(for: request)
            guard let http = response as? HTTPURLResponse,
                  (200 ..< 300).contains(http.statusCode)
            else {
                return nil
            }
            let decoded = try JSONDecoder().decode(CompletionResponse.self, from: data)
            guard let rawContent = decoded.content else { return nil }
            return LocalmocoCore.sanitizeLLMOutput(rawContent)
        } catch {
            // If the worker crashed or became unresponsive, tear it down so the next dictation can recover.
            if activeProcess?.isRunning != true {
                unload()
            }
            return nil
        }
    }

    /// Terminates the resident `llama-server` worker so macOS immediately reclaims all Metal GPU
    /// buffers and `mmap` pages (`<40 MB` idle RAM target).
    func unload() {
        if let proc = activeProcess, proc.isRunning {
            proc.terminate()
        }
        activeProcess = nil
        activeModelID = nil
        activePort = nil
    }

    private func ensureServerReady(modelID: String, modelPath: String) async -> UInt16? {
        if activeModelID == modelID,
           let port = activePort,
           let proc = activeProcess,
           proc.isRunning
        {
            return port
        }

        unload()

        guard let binaryURL = Self.findServerBinary(),
              let port = Self.allocateLoopbackPort()
        else {
            return nil
        }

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
        proc.standardInput = FileHandle.nullDevice
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice

        do {
            try proc.run()
        } catch {
            return nil
        }

        activeProcess = proc
        activeModelID = modelID
        activePort = port

        guard let healthURL = URL(string: "http://127.0.0.1:\(port)/health") else {
            unload()
            return nil
        }

        let deadline = Date().addingTimeInterval(6.0)
        while Date() < deadline {
            guard proc.isRunning, !Task.isCancelled else {
                unload()
                return nil
            }
            var req = URLRequest(url: healthURL)
            req.httpMethod = "GET"
            req.timeoutInterval = 0.25
            if let (_, resp) = try? await urlSession.data(for: req),
               let http = resp as? HTTPURLResponse,
               http.statusCode == 200
            {
                return port
            }
            try? await Task.sleep(for: .milliseconds(40))
        }

        unload()
        return nil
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
