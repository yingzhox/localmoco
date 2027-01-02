import AppKit
import Foundation

/// Structured result returned by a [`DictationBackend`].
struct DictationResult: Sendable {
    let rawText: String
    let cleanedText: String
    /// Set to `false` for dry-run/placeholder backends so real user editors are never overwritten.
    let shouldInject: Bool
}

/// Optional override backend protocol (used by future `FluidAudio` / `mlx-swift` fast paths or tests).
protocol DictationBackend: Sendable {
    func transcribeAndClean(samples16k: [Float], context: LocalAppContext) async -> DictationResult?
}

/// Coordinates macOS OS integration (`GlobalHotkeyMonitor`, `AudioCaptureService`,
/// `AppleOnDeviceSpeechEngine`, `ActiveAppContextReader`, and `FloatingPillPanel`)
/// with the Rust core via `LocalmocoCoreSession` and `LocalmocoCore.cleanupText`.
@MainActor
final class DictationCoordinator {
    let appState: LocalmocoAppState
    let permissions: PermissionsManager
    private let coreSession = LocalmocoCoreSession()
    private let llamaCleanupRunner = LocalLlamaCleanupRunner()
    private let parakeetRunner = LocalParakeetCoreMLRunner()
    private let speechEngine = AppleOnDeviceSpeechEngine()
    #if compiler(>=6.2)
    private let modernSpeechStorage: AnyObject? = {
        if #available(macOS 26.0, *) {
            return AppleSpeechAnalyzerEngine()
        }
        return nil
    }()
    #endif
    private let hotkeyMonitor = GlobalHotkeyMonitor()
    private let audioCapture = AudioCaptureService()
    private let customBackend: (any DictationBackend)?

    private var hudPanel: FloatingPillPanel?
    private var activeContext: LocalAppContext?
    private var activeIsBlocked: Bool = false
    private var sessionStartDate: Date?
    private var activeCaptureGeneration: UInt64?
    private var activeSpeechGeneration: UInt64?
    private var activeSpeechUsesModernAnalyzer: Bool = false
    private var activeSessionUsesParakeetCoreML: Bool = false
    private var activeSessionID: UInt64 = 0
    private var elapsedTimerTask: Task<Void, Never>?
    private var sessionTask: Task<Void, Never>?
    private var idleUnloadTask: Task<Void, Never>?

    /// Matches `RuntimeMemoryConfig.default().idle_unload_secs` (15 min / 900 s) in `localmoco-core`.
    static let idleUnloadDelaySeconds: Int = 15 * 60
    static var idleUnloadDelayMinutes: Int { idleUnloadDelaySeconds / 60 }

    /// Scales the buffered Apple Speech fallback deadline with recording length (16 kHz)
    /// while keeping short clips fast (800 ms floor) and capping long recordings at 10 s.
    private nonisolated static func bufferedFallbackTimeoutMs(sampleCount: Int) -> Int {
        let audioSeconds = max(0, sampleCount) / 16_000
        return min(10_000, max(800, 800 + audioSeconds * 150))
    }

    init(
        appState: LocalmocoAppState,
        permissions: PermissionsManager,
        backend: (any DictationBackend)? = nil
    ) {
        self.appState = appState
        self.permissions = permissions
        self.customBackend = backend

        permissions.onDidBecomeActive = { [weak self] in
            _ = self?.startHotkeyMonitoring()
        }

        speechEngine.onPartial = { [weak self] generation, partialText in
            guard let self,
                  !self.activeSpeechUsesModernAnalyzer,
                  self.activeSpeechGeneration == generation,
                  let context = self.activeContext
            else { return }
            self.updateHUDPartial(partialText, context: context)
        }

        #if compiler(>=6.2)
        if #available(macOS 26.0, *), let modern = modernSpeechStorage as? AppleSpeechAnalyzerEngine {
            modern.onPartial = { [weak self] generation, partialText in
                guard let self,
                      self.activeSpeechUsesModernAnalyzer,
                      self.activeSpeechGeneration == generation,
                      let context = self.activeContext
                else { return }
                self.updateHUDPartial(partialText, context: context)
            }
            modern.onReadinessChanged = { [weak self] ready in
                self?.appState.speechAnalyzerAvailable = ready
            }
            modern.prepareIfAvailable()
        }
        #endif

        hotkeyMonitor.onStart = { [weak self] in
            self?.beginDictation()
        }
        hotkeyMonitor.onFinish = { [weak self] in
            self?.finishDictation()
        }
        hotkeyMonitor.onCancel = { [weak self] in
            self?.cancelDictation()
        }
    }

    @discardableResult
    func startHotkeyMonitoring() -> Bool {
        permissions.refresh()
        let active = hotkeyMonitor.start()
        appState.isHotkeyActive = active
        return active
    }

    func stopAll() {
        idleUnloadTask?.cancel()
        idleUnloadTask = nil
        cancelDictation(rearmIdleUnload: false)
        // Signal any running llama-server child synchronously before applicationWillTerminate returns.
        llamaCleanupRunner.terminateSynchronously()
        let parakeetRunner = self.parakeetRunner
        Task { await parakeetRunner.unload() }
        hotkeyMonitor.stop()
        appState.isHotkeyActive = false
    }

    func toggleHUD() {
        if let panel = hudPanel, panel.isVisible {
            hidePanelOnly()
            return
        }
        showHUD(autoDismiss: nil)
    }

    #if DEBUG
    func previewHUDState(_ newState: DictationHUDState, amplitude: Double, autoDismiss: Double? = nil) {
        appState.hudState = newState
        appState.liveAmplitude = amplitude
        showHUD(autoDismiss: autoDismiss)
    }
    #endif

    // MARK: - Live Push-to-Talk Lifecycle

    private func beginDictation() {
        idleUnloadTask?.cancel()
        idleUnloadTask = nil
        sessionTask?.cancel()
        sessionTask = nil
        speechEngine.cancel()
        cancelModernSpeech()
        activeSpeechGeneration = nil
        activeSpeechUsesModernAnalyzer = false
        activeSessionUsesParakeetCoreML = false
        activeIsBlocked = false
        activeSessionID &+= 1
        let currentSessionID = activeSessionID
        let languageMode = appState.languageMode
        sessionStartDate = Date()

        // Start on-device streaming ASR and live mic capture FIRST so slow AX IPC in
        // Electron apps (Cursor, Slack, Chrome) never clips the user's first spoken syllable.
        audioCapture.onAudioBuffer = nil
        audioCapture.onSamples16k = nil
        var retainSamples16k = true
        if customBackend == nil {
            if appState.selectedAsrModelID == LocalParakeetCoreMLRunner.modelID,
               LocalParakeetCoreMLRunner.isInstalledOnDisk()
            {
                activeSessionUsesParakeetCoreML = true
                retainSamples16k = true
            } else if let modernGen = startModernSpeechIfReady(languageMode: languageMode) {
                activeSpeechGeneration = modernGen
                activeSpeechUsesModernAnalyzer = true
                #if compiler(>=6.2)
                if #available(macOS 26.0, *), let modern = modernSpeechStorage as? AppleSpeechAnalyzerEngine {
                    audioCapture.onSamples16k = { samples in
                        modern.appendSamples16k(samples, generation: modernGen)
                    }
                }
                #endif
            } else if let speechGen = try? speechEngine.start(languageMode: languageMode) {
                activeSpeechGeneration = speechGen
                activeSpeechUsesModernAnalyzer = false
                // Legacy SFSpeechRecognizer consumes live buffers directly; no 16 kHz copy needed.
                retainSamples16k = false
                let engine = self.speechEngine
                audioCapture.onAudioBuffer = { buffer in
                    engine.append(buffer: buffer, generation: speechGen)
                }
            }
        }

        let captureGen: UInt64
        do {
            captureGen = try audioCapture.start(retainSamples16k: retainSamples16k)
            activeCaptureGeneration = captureGen
        } catch {
            hotkeyMonitor.resetSessionState()
            cancelDictation()
            return
        }

        let context = ActiveAppContextReader.captureSnapshot(
            includeSurroundingText: appState.surroundingCaretContext,
            includeWindowTitle: appState.ideSymbolHints
        )
        activeContext = context

        let isBlocked = appState.isAppBlocked(bundleID: context.appID)
        activeIsBlocked = isBlocked
        if isBlocked {
            appState.hudState = .privacyLocked(appName: context.appName)
        } else {
            appState.hudState = .listening(elapsedSeconds: 0.0, appName: context.appName)
        }
        showHUD(autoDismiss: nil)

        if customBackend == nil && activeSpeechGeneration == nil && !activeSessionUsesParakeetCoreML {
            let coreSession = self.coreSession
            let clearVoice = appState.clearVoiceEnabled
            let neuralVad = appState.neuralVadEnabled
            let smartTurn = appState.smartTurnEnabled
            let vadSensitivity = Float(appState.vadSensitivity)
            let silenceTimeoutMs = UInt64(appState.silenceTimeoutMs.rounded())
            sessionTask = Task { [weak self] in
                await coreSession.cancel()
                _ = await coreSession.configureFrontend(
                    clearVoiceEnabled: clearVoice,
                    neuralVadEnabled: neuralVad,
                    smartTurnEnabled: smartTurn,
                    vadSensitivity: vadSensitivity,
                    silenceTimeoutMs: silenceTimeoutMs
                )
                let started = await coreSession.start(context: context, languageMode: languageMode)
                guard !started else { return }
                await MainActor.run {
                    guard let self, self.activeSessionID == currentSessionID else { return }
                    self.hotkeyMonitor.resetSessionState()
                    self.cancelDictation()
                }
            }
        }

        startHUDTicker(appName: context.appName, captureGeneration: captureGen, isBlocked: isBlocked)
    }

    private func finishDictation() {
        elapsedTimerTask?.cancel()
        elapsedTimerTask = nil
        activeCaptureGeneration = nil
        audioCapture.onAudioBuffer = nil
        audioCapture.onSamples16k = nil

        let (samples, hadAudio) = audioCapture.stopAndDrainSamples()
        let context = activeContext ?? LocalAppContext(
            processID: 0,
            appID: "",
            appName: "Unknown",
            windowTitle: nil,
            surroundingText: nil,
            focusedElement: nil
        )
        let speechGen = activeSpeechGeneration
        let usedModernSpeech = activeSpeechUsesModernAnalyzer
        let usedParakeetCoreML = activeSessionUsesParakeetCoreML
        activeSpeechGeneration = nil
        activeSpeechUsesModernAnalyzer = false
        activeSessionUsesParakeetCoreML = false
        activeContext = nil
        activeIsBlocked = false
        appState.liveAmplitude = 0.0

        let previousStartTask = sessionTask
        guard hadAudio else {
            speechEngine.cancel()
            cancelModernSpeech()
            let coreSession = self.coreSession
            var cleanupTask: Task<Void, Never>?
            if customBackend == nil && speechGen == nil && !usedParakeetCoreML {
                cleanupTask = Task {
                    _ = await previousStartTask?.value
                    await coreSession.cancel()
                }
                sessionTask = cleanupTask
            }
            resetAndHideHUD()
            scheduleIdleUnload(after: cleanupTask)
            return
        }

        let currentSessionID = activeSessionID
        let languageMode = appState.languageMode
        let cleanupModelID = appState.selectedCleanupModelID
        let vocabularyHints = appState.customVocabulary
        let allowCloudBoost = appState.allowCloudBoost
        let cloudThreshold = Float(appState.cloudEscalationThreshold)
        appState.hudState = .finalizing
        showHUD(autoDismiss: nil)

        let finishStarted = Date()
        let coreSession = self.coreSession
        let llamaRunner = self.llamaCleanupRunner
        let parakeetRunner = self.parakeetRunner
        let speechEngine = self.speechEngine
        #if compiler(>=6.2)
        let modernStorage = self.modernSpeechStorage
        #endif
        let backendOverride = self.customBackend

        sessionTask = Task { [weak self] in
            _ = await previousStartTask?.value
            guard !Task.isCancelled else { return }

            let result: DictationResult?
            if let backendOverride {
                result = await backendOverride.transcribeAndClean(samples16k: samples, context: context)
            } else if usedParakeetCoreML || speechGen != nil {
                let speechOut: SpeechRecognitionOutput?
                if usedParakeetCoreML {
                    if let parakeetOut = await parakeetRunner.transcribe(samples16k: samples),
                       !parakeetOut.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    {
                        speechOut = SpeechRecognitionOutput(
                            text: parakeetOut.text,
                            confidence: parakeetOut.confidence,
                            isFinal: true
                        )
                    } else if !Task.isCancelled,
                              let fallbackGen = await MainActor.run(body: { [weak self] in
                                  self?.startBufferedLegacyFallbackIfActive(
                                      sessionID: currentSessionID,
                                      samples16k: samples,
                                      languageMode: languageMode
                                  )
                              })
                    {
                        speechOut = await speechEngine.finish(
                            generation: fallbackGen,
                            timeoutMs: Self.bufferedFallbackTimeoutMs(sampleCount: samples.count)
                        )
                    } else {
                        speechOut = nil
                    }
                } else if let speechGen, usedModernSpeech {
                    var modernOut: SpeechRecognitionOutput?
                    #if compiler(>=6.2)
                    if #available(macOS 26.0, *), let modern = modernStorage as? AppleSpeechAnalyzerEngine {
                        modernOut = await modern.finish(generation: speechGen)
                    }
                    #endif
                    if let modernOut {
                        speechOut = modernOut
                    } else if !Task.isCancelled,
                              let fallbackGen = await MainActor.run(body: { [weak self] in
                                  self?.startBufferedLegacyFallbackIfActive(
                                      sessionID: currentSessionID,
                                      samples16k: samples,
                                      languageMode: languageMode
                                  )
                              })
                    {
                        speechOut = await speechEngine.finish(
                            generation: fallbackGen,
                            timeoutMs: Self.bufferedFallbackTimeoutMs(sampleCount: samples.count)
                        )
                    } else {
                        speechOut = nil
                    }
                } else if let speechGen {
                    speechOut = await speechEngine.finish(generation: speechGen)
                } else {
                    speechOut = nil
                }

                guard !Task.isCancelled else { return }
                if let speechOut {
                    let llmCleaned = await llamaRunner.clean(
                        modelID: cleanupModelID,
                        rawText: speechOut.text,
                        confidence: speechOut.confidence,
                        context: context,
                        vocabularyHints: vocabularyHints,
                        languageMode: languageMode
                    )
                    let finalCleaned: String
                    if let llmCleaned, !llmCleaned.isEmpty {
                        finalCleaned = llmCleaned
                    } else {
                        let fallback = LocalmocoCore.cleanupText(
                            rawText: speechOut.text,
                            confidence: speechOut.confidence,
                            context: context,
                            vocabularyHints: vocabularyHints,
                            languageMode: languageMode,
                            allowCloudBoost: allowCloudBoost,
                            cloudThreshold: cloudThreshold
                        )
                        finalCleaned = fallback.cleanedText
                    }
                    result = finalCleaned.isEmpty
                        ? nil
                        : DictationResult(
                            rawText: speechOut.text,
                            cleanedText: finalCleaned,
                            // Only auto-insert finalized transcripts; incomplete/timed-out hypotheses stay in history.
                            shouldInject: speechOut.isFinal
                        )
                } else {
                    result = nil
                }
            } else {
                let pushed = await coreSession.pushAudio(samples)
                if pushed, let output = await coreSession.finish(), !output.cleanedText.isEmpty {
                    result = DictationResult(
                        rawText: output.cleanedText,
                        cleanedText: output.cleanedText,
                        shouldInject: false
                    )
                } else {
                    await coreSession.cancel()
                    result = nil
                }
            }

            await MainActor.run {
                guard let self, !Task.isCancelled, self.activeSessionID == currentSessionID else { return }
                guard let result else {
                    self.resetAndHideHUD()
                    self.scheduleIdleUnload()
                    return
                }

                let inserted = result.shouldInject
                    && ActiveAppContextReader.injectText(result.cleanedText, expectedContext: context)
                let latencyMs = max(1, Int(Date().timeIntervalSince(finishStarted) * 1_000))

                self.appState.recordHistory(
                    appName: context.appName,
                    latencyMs: latencyMs,
                    rawText: result.rawText,
                    cleanedText: result.cleanedText
                )

                if inserted {
                    self.appState.hudState = .inserted(appName: context.appName, latencyMs: latencyMs)
                } else {
                    self.appState.hudState = .captured(appName: context.appName, latencyMs: latencyMs)
                }
                self.showHUD(autoDismiss: 1.1)
                self.scheduleIdleUnload()
            }
        }
    }

    private func scheduleIdleUnload(after prerequisite: Task<Void, Never>? = nil) {
        idleUnloadTask?.cancel()
        let keepWarm = appState.keepCleanupWarm
        let coreSession = self.coreSession
        let llamaRunner = self.llamaCleanupRunner
        let parakeetRunner = self.parakeetRunner
        idleUnloadTask = Task {
            if let prerequisite {
                _ = await prerequisite.value
            }
            if keepWarm {
                try? await Task.sleep(for: .seconds(Self.idleUnloadDelaySeconds))
            }
            guard !Task.isCancelled else { return }
            _ = await coreSession.unloadIdle()
            await llamaRunner.unload()
            await parakeetRunner.unload()
        }
    }

    private func cancelDictation(rearmIdleUnload: Bool = true) {
        guard activeCaptureGeneration != nil
            || activeSpeechGeneration != nil
            || activeSessionUsesParakeetCoreML
            || sessionTask != nil
            || appState.hudState != .idle
        else {
            return
        }
        activeSessionID &+= 1
        activeCaptureGeneration = nil
        activeSpeechGeneration = nil
        activeSpeechUsesModernAnalyzer = false
        activeSessionUsesParakeetCoreML = false
        activeIsBlocked = false
        audioCapture.onAudioBuffer = nil
        audioCapture.onSamples16k = nil
        elapsedTimerTask?.cancel()
        elapsedTimerTask = nil
        let previousSessionTask = sessionTask
        previousSessionTask?.cancel()
        sessionTask = nil
        speechEngine.cancel()
        cancelModernSpeech()
        audioCapture.stopAndDiscard()
        activeContext = nil
        resetAndHideHUD()

        var cancelCoreTask: Task<Void, Never>?
        if customBackend == nil {
            let coreSession = self.coreSession
            cancelCoreTask = Task {
                _ = await previousSessionTask?.value
                await coreSession.cancel()
            }
        }
        if rearmIdleUnload {
            scheduleIdleUnload(after: cancelCoreTask)
        }
    }

    private func updateHUDPartial(_ partialText: String, context: LocalAppContext) {
        if !activeIsBlocked {
            appState.hudState = .streaming(partialText: partialText, appName: context.appName)
            if appState.isHUDVisible {
                hudPanel?.show(placement: appState.hudPlacement)
            }
        }
    }

    private func startBufferedLegacyFallbackIfActive(
        sessionID: UInt64,
        samples16k: [Float],
        languageMode: LanguageModeOption
    ) -> UInt64? {
        guard !Task.isCancelled, activeSessionID == sessionID else { return nil }
        return speechEngine.startBuffered(samples16k: samples16k, languageMode: languageMode)
    }

    private func startModernSpeechIfReady(languageMode: LanguageModeOption) -> UInt64? {
        #if compiler(>=6.2)
        if #available(macOS 26.0, *), let modern = modernSpeechStorage as? AppleSpeechAnalyzerEngine {
            return try? modern.start(languageMode: languageMode)
        }
        #endif
        return nil
    }

    private func cancelModernSpeech() {
        #if compiler(>=6.2)
        if #available(macOS 26.0, *), let modern = modernSpeechStorage as? AppleSpeechAnalyzerEngine {
            modern.cancel()
        }
        #endif
    }

    private func startHUDTicker(appName: String, captureGeneration: UInt64, isBlocked: Bool) {
        elapsedTimerTask?.cancel()
        elapsedTimerTask = Task { [weak self] in
            var tick: UInt64 = 0
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(33))
                guard let self, !Task.isCancelled, self.activeCaptureGeneration == captureGeneration else {
                    break
                }
                if let amplitude = self.audioCapture.currentAmplitude(for: captureGeneration) {
                    self.appState.liveAmplitude = amplitude
                }
                tick &+= 1
                if !isBlocked && tick % 3 == 0, let start = self.sessionStartDate {
                    if case .listening = self.appState.hudState {
                        self.appState.hudState = .listening(
                            elapsedSeconds: Date().timeIntervalSince(start),
                            appName: appName
                        )
                    }
                }
            }
        }
    }

    private func showHUD(autoDismiss: Double?) {
        let panel = hudPanel ?? FloatingPillPanel(appState: appState)
        hudPanel = panel
        appState.isHUDVisible = true
        panel.show(placement: appState.hudPlacement, autoDismissAfter: autoDismiss) { [weak self] in
            self?.resetAndHideHUD()
        }
    }

    private func hidePanelOnly() {
        hudPanel?.hide()
        appState.isHUDVisible = false
    }

    private func resetAndHideHUD() {
        hudPanel?.hide()
        appState.isHUDVisible = false
        appState.hudState = .idle
        appState.liveAmplitude = 0.0
    }
}
