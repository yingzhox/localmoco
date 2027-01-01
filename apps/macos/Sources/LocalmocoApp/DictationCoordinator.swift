import AppKit
import Foundation

/// Structured result returned by a [`DictationBackend`].
struct DictationResult: Sendable {
    let rawText: String
    let cleanedText: String
    /// Set to `false` for dry-run/placeholder backends so real user editors are never overwritten.
    let shouldInject: Bool
}

/// Pluggable transcription + cleanup backend boundary.
/// TODO(M2c): Evolve to streaming (`pushAudio` + `finish`) backed by UniFFI (`localmoco-ffi`)
/// / `FluidAudio` + `mlx-swift`.
protocol DictationBackend: Sendable {
    func transcribeAndClean(samples16k: [Float], context: LocalAppContext) async -> DictationResult?
}

/// Dry-run placeholder backend used until UniFFI / local ASR weights are linked in M2c.
/// Records captured duration in local history without pasting placeholder text into user apps.
struct PlaceholderDictationBackend: DictationBackend {
    func transcribeAndClean(samples16k: [Float], context: LocalAppContext) async -> DictationResult? {
        guard !samples16k.isEmpty else { return nil }
        let durationMs = (samples16k.count * 1_000) / 16_000
        let msg = "Captured \(durationMs) ms for \(context.appName) (ASR backend pending M2c)"
        return DictationResult(rawText: msg, cleanedText: msg, shouldInject: false)
    }
}

/// Coordinates macOS OS integration (`GlobalHotkeyMonitor`, `AudioCaptureService`,
/// `ActiveAppContextReader`, and `FloatingPillPanel`).
///
/// TODO(M2c): Delegate session state transitions (`Idle -> Recording -> Finalizing -> Idle`)
/// directly to `DictationSession` via `localmoco-ffi`.
@MainActor
final class DictationCoordinator {
    let appState: LocalmocoAppState
    let permissions: PermissionsManager
    private let hotkeyMonitor = GlobalHotkeyMonitor()
    private let audioCapture = AudioCaptureService()
    private let backend: any DictationBackend

    private var hudPanel: FloatingPillPanel?
    private var activeContext: LocalAppContext?
    private var sessionStartDate: Date?
    private var activeCaptureGeneration: UInt64?
    private var activeSessionID: UInt64 = 0
    private var elapsedTimerTask: Task<Void, Never>?
    private var finishTask: Task<Void, Never>?

    init(
        appState: LocalmocoAppState,
        permissions: PermissionsManager,
        backend: any DictationBackend = PlaceholderDictationBackend()
    ) {
        self.appState = appState
        self.permissions = permissions
        self.backend = backend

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
        finishTask?.cancel()
        finishTask = nil
        activeSessionID &+= 1

        let context = ActiveAppContextReader.captureSnapshot(
            includeSurroundingText: appState.surroundingCaretContext
        )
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

        guard !samples.isEmpty else {
            resetAndHideHUD()
            return
        }

        let currentSessionID = activeSessionID
        appState.hudState = .finalizing
        showHUD(autoDismiss: nil)

        let finishStarted = Date()
        finishTask?.cancel()
        finishTask = Task { [weak self] in
            guard let self else { return }
            let result = await backend.transcribeAndClean(samples16k: samples, context: context)
            guard !Task.isCancelled, self.activeSessionID == currentSessionID else { return }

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

            if result.shouldInject {
                if ActiveAppContextReader.injectText(result.cleanedText) {
                    self.appState.hudState = .inserted(appName: context.appName, latencyMs: latencyMs)
                } else {
                    self.appState.hudState = .captured(appName: context.appName, latencyMs: latencyMs)
                }
            } else {
                self.appState.hudState = .captured(appName: context.appName, latencyMs: latencyMs)
            }
            self.showHUD(autoDismiss: 1.1)
        }
    }

    private func cancelDictation() {
        guard activeCaptureGeneration != nil || finishTask != nil || appState.hudState != .idle else {
            return
        }
        activeSessionID &+= 1
        activeCaptureGeneration = nil
        elapsedTimerTask?.cancel()
        elapsedTimerTask = nil
        finishTask?.cancel()
        finishTask = nil
        audioCapture.stopAndDiscard()
        activeContext = nil
        resetAndHideHUD()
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
