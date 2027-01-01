import AppKit
import Foundation

/// Structured result returned by a [`DictationBackend`].
struct DictationResult: Sendable {
    let rawText: String
    let cleanedText: String
    /// Set to `false` for dry-run/placeholder backends so real user editors are never overwritten.
    let shouldInject: Bool
}

/// Optional override backend protocol (used by future macOS-native `FluidAudio` / `mlx-swift`
/// fast paths or tests). By default, `DictationCoordinator` executes directly in `LocalmocoCoreSession`.
protocol DictationBackend: Sendable {
    func transcribeAndClean(samples16k: [Float], context: LocalAppContext) async -> DictationResult?
}

/// Coordinates macOS OS integration (`GlobalHotkeyMonitor`, `AudioCaptureService`,
/// `ActiveAppContextReader`, and `FloatingPillPanel`) with the Rust core via `LocalmocoCoreSession`.
@MainActor
final class DictationCoordinator {
    let appState: LocalmocoAppState
    let permissions: PermissionsManager
    private let coreSession = LocalmocoCoreSession()
    private let hotkeyMonitor = GlobalHotkeyMonitor()
    private let audioCapture = AudioCaptureService()
    private let customBackend: (any DictationBackend)?

    private var hudPanel: FloatingPillPanel?
    private var activeContext: LocalAppContext?
    private var sessionStartDate: Date?
    private var activeCaptureGeneration: UInt64?
    private var activeSessionID: UInt64 = 0
    private var elapsedTimerTask: Task<Void, Never>?
    private var sessionTask: Task<Void, Never>?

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
        cancelDictation()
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
        sessionTask?.cancel()
        sessionTask = nil
        activeSessionID &+= 1
        let currentSessionID = activeSessionID

        let context = ActiveAppContextReader.captureSnapshot(
            includeSurroundingText: appState.surroundingCaretContext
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

        do {
            activeCaptureGeneration = try audioCapture.start()
        } catch {
            hotkeyMonitor.resetSessionState()
            cancelDictation()
            return
        }

        if customBackend == nil {
            let coreSession = self.coreSession
            sessionTask = Task { [weak self] in
                await coreSession.cancel()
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

        let samples = audioCapture.stopAndDrainSamples()
        let context = activeContext ?? LocalAppContext(appID: "", appName: "Unknown", surroundingText: nil)
        activeContext = nil
        appState.liveAmplitude = 0.0

        let previousStartTask = sessionTask
        guard !samples.isEmpty else {
            let coreSession = self.coreSession
            if customBackend == nil {
                sessionTask = Task {
                    _ = await previousStartTask?.value
                    await coreSession.cancel()
                }
            }
            resetAndHideHUD()
            return
        }

        let currentSessionID = activeSessionID
        appState.hudState = .finalizing
        showHUD(autoDismiss: nil)

        let finishStarted = Date()
        let coreSession = self.coreSession
        let backendOverride = self.customBackend

        sessionTask = Task { [weak self] in
            // Ensure `coreSession.start(...)` completed before pushing audio off `@MainActor`.
            _ = await previousStartTask?.value
            guard !Task.isCancelled else { return }

            let result: DictationResult?
            if let backendOverride {
                result = await backendOverride.transcribeAndClean(samples16k: samples, context: context)
            } else {
                let pushed = await coreSession.pushAudio(samples)
                if pushed, let output = await coreSession.finish(), !output.cleanedText.isEmpty {
                    result = DictationResult(
                        rawText: output.cleanedText,
                        cleanedText: output.cleanedText,
                        // Placeholder ASR inside `localmoco-ffi` stays dry-run until real ASR weights land.
                        shouldInject: false
                    )
                } else {
                    await coreSession.cancel()
                    result = nil
                }
            }

            await MainActor.run {
                guard let self, !Task.isCancelled, self.activeSessionID == currentSessionID else { return }
                let latencyMs = max(1, Int(Date().timeIntervalSince(finishStarted) * 1_000))
                guard let result else {
                    self.resetAndHideHUD()
                    return
                }

                self.appState.recordHistory(
                    appName: context.appName,
                    latencyMs: latencyMs,
                    rawText: result.rawText,
                    cleanedText: result.cleanedText
                )

                if result.shouldInject, ActiveAppContextReader.injectText(result.cleanedText) {
                    self.appState.hudState = .inserted(appName: context.appName, latencyMs: latencyMs)
                } else {
                    self.appState.hudState = .captured(appName: context.appName, latencyMs: latencyMs)
                }
                self.showHUD(autoDismiss: 1.1)
            }
        }
    }

    private func cancelDictation() {
        guard activeCaptureGeneration != nil || sessionTask != nil || appState.hudState != .idle else {
            return
        }
        activeSessionID &+= 1
        activeCaptureGeneration = nil
        elapsedTimerTask?.cancel()
        elapsedTimerTask = nil
        sessionTask?.cancel()
        sessionTask = nil
        audioCapture.stopAndDiscard()
        activeContext = nil
        resetAndHideHUD()

        if customBackend == nil {
            let coreSession = self.coreSession
            Task {
                await coreSession.cancel()
            }
        }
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
