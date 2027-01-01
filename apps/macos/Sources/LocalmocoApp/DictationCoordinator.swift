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
    private var sessionStartDate: Date?
    private var activeCaptureGeneration: UInt64?
    private var activeSpeechGeneration: UInt64?
    private var activeSpeechUsesModernAnalyzer: Bool = false
    private var activeSessionID: UInt64 = 0
    private var elapsedTimerTask: Task<Void, Never>?
    private var sessionTask: Task<Void, Never>?
    private var idleUnloadTask: Task<Void, Never>?

    private static let idleUnloadDelaySeconds: Int = 15 * 60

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

        audioCapture.onAmplitude = { [weak self] generation, amplitude in
            guard let self, self.activeCaptureGeneration == generation else { return }
            self.appState.liveAmplitude = amplitude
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
        activeSessionID &+= 1
        let currentSessionID = activeSessionID

        let context = ActiveAppContextReader.captureSnapshot(
            includeSurroundingText: appState.surroundingCaretContext,
            includeWindowTitle: appState.ideSymbolHints
        )
        let languageMode = appState.languageMode
        activeContext = context
        sessionStartDate = Date()

        let isBlocked = appState.isAppBlocked(bundleID: context.appID)
        if isBlocked {
            appState.hudState = .privacyLocked(appName: context.appName)
        } else {
            appState.hudState = .listening(elapsedSeconds: 0.0, appName: context.appName)
        }
        showHUD(autoDismiss: nil)

        // Start on-device streaming ASR: prefer macOS 26+ SpeechAnalyzer when its asset is
        // installed, falling back seamlessly to SFSpeechRecognizer.
        audioCapture.onAudioBuffer = nil
        audioCapture.onSamples16k = nil
        if customBackend == nil {
            if let modernGen = startModernSpeechIfReady(languageMode: languageMode) {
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
                let engine = self.speechEngine
                audioCapture.onAudioBuffer = { buffer in
                    engine.append(buffer: buffer, generation: speechGen)
                }
            }
        }

        do {
            activeCaptureGeneration = try audioCapture.start()
        } catch {
            hotkeyMonitor.resetSessionState()
            cancelDictation()
            return
        }

        if customBackend == nil && activeSpeechGeneration == nil {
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

        if !isBlocked {
            startElapsedTicker(appName: context.appName)
        }
    }

    private func finishDictation() {
        elapsedTimerTask?.cancel()
        elapsedTimerTask = nil
        activeCaptureGeneration = nil
        audioCapture.onAudioBuffer = nil
        audioCapture.onSamples16k = nil

        let samples = audioCapture.stopAndDrainSamples()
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
        activeSpeechGeneration = nil
        activeSpeechUsesModernAnalyzer = false
        activeContext = nil
        appState.liveAmplitude = 0.0

        let previousStartTask = sessionTask
        guard !samples.isEmpty else {
            speechEngine.cancel()
            cancelModernSpeech()
            let coreSession = self.coreSession
            var cleanupTask: Task<Void, Never>?
            if customBackend == nil && speechGen == nil {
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
        let vocabularyHints = appState.customVocabulary
        let allowCloudBoost = appState.allowCloudBoost
        let cloudThreshold = Float(appState.cloudEscalationThreshold)
        appState.hudState = .finalizing
        showHUD(autoDismiss: nil)

        let finishStarted = Date()
        let coreSession = self.coreSession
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
            } else if let speechGen {
                let speechOut: SpeechRecognitionOutput?
                if usedModernSpeech {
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
                        speechOut = await speechEngine.finish(generation: fallbackGen, timeoutMs: 800)
                    } else {
                        speechOut = nil
                    }
                } else {
                    speechOut = await speechEngine.finish(generation: speechGen)
                }

                if let speechOut {
                    let cleanup = LocalmocoCore.cleanupText(
                        rawText: speechOut.text,
                        confidence: speechOut.confidence,
                        context: context,
                        vocabularyHints: vocabularyHints,
                        languageMode: languageMode,
                        allowCloudBoost: allowCloudBoost,
                        cloudThreshold: cloudThreshold
                    )
                    result = cleanup.cleanedText.isEmpty
                        ? nil
                        : DictationResult(
                            rawText: speechOut.text,
                            cleanedText: cleanup.cleanedText,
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
        idleUnloadTask = Task {
            if let prerequisite {
                _ = await prerequisite.value
            }
            if keepWarm {
                try? await Task.sleep(for: .seconds(Self.idleUnloadDelaySeconds))
            }
            guard !Task.isCancelled else { return }
            _ = await coreSession.unloadIdle()
        }
    }

    private func cancelDictation(rearmIdleUnload: Bool = true) {
        guard activeCaptureGeneration != nil
            || activeSpeechGeneration != nil
            || sessionTask != nil
            || appState.hudState != .idle
        else {
            return
        }
        activeSessionID &+= 1
        activeCaptureGeneration = nil
        activeSpeechGeneration = nil
        activeSpeechUsesModernAnalyzer = false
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
        if !appState.isAppBlocked(bundleID: context.appID) {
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

    private func startElapsedTicker(appName: String) {
        elapsedTimerTask?.cancel()
        elapsedTimerTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(100))
                guard let self, !Task.isCancelled, let start = self.sessionStartDate else { break }
                if case .listening = self.appState.hudState {
                    self.appState.hudState = .listening(
                        elapsedSeconds: Date().timeIntervalSince(start),
                        appName: appName
                    )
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
