import AppKit
import ApplicationServices
import AVFoundation
import CoreGraphics
import Observation
import Speech

enum PermissionStatus: Equatable, Sendable {
    case granted
    case denied
    case undetermined
}

enum SystemSettingsPane: String, Sendable {
    case microphone = "Privacy_Microphone"
    case speechRecognition = "Privacy_SpeechRecognition"
    case accessibility = "Privacy_Accessibility"
    case inputMonitoring = "Privacy_ListenEvent"
}

/// Checks and requests the macOS TCC permissions required for Localmoco:
/// Microphone, Speech Recognition (on-device), Accessibility (`AXUIElement`), and Input Monitoring (`CGEventTap`).
@MainActor
@Observable
final class PermissionsManager {
    var microphone: PermissionStatus = .undetermined
    var speechRecognition: PermissionStatus = .undetermined
    var accessibility: PermissionStatus = .denied
    var inputMonitoring: PermissionStatus = .denied

    var onDidBecomeActive: (@MainActor () -> Void)?
    @ObservationIgnored private nonisolated(unsafe) var activeObserver: NSObjectProtocol?

    var allGranted: Bool {
        microphone == .granted
            && speechRecognition == .granted
            && accessibility == .granted
            && inputMonitoring == .granted
    }

    init() {
        refresh()
        activeObserver = NotificationCenter.default.addObserver(
            forName: NSApplication.didBecomeActiveNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.refresh()
                self.onDidBecomeActive?()
            }
        }
    }

    deinit {
        if let activeObserver {
            NotificationCenter.default.removeObserver(activeObserver)
        }
    }

    func refresh() {
        microphone = Self.currentMicrophoneStatus()
        speechRecognition = Self.currentSpeechStatus()
        accessibility = AXIsProcessTrusted() ? .granted : .denied
        inputMonitoring = CGPreflightListenEventAccess() ? .granted : .denied
    }

    func requestMicrophone() {
        if Self.currentMicrophoneStatus() == .denied {
            openSystemSettings(.microphone)
            return
        }
        AVCaptureDevice.requestAccess(for: .audio) { [weak self] _ in
            Task { @MainActor in
                self?.refresh()
            }
        }
    }

    func requestSpeechRecognition() {
        // Defense-in-depth: never call `SFSpeechRecognizer.requestAuthorization` without the
        // required usage description in the process Info.plist (which causes a TCC abort).
        guard Bundle.main.object(forInfoDictionaryKey: "NSSpeechRecognitionUsageDescription") != nil else {
            openSystemSettings(.speechRecognition)
            return
        }
        if Self.currentSpeechStatus() == .denied {
            openSystemSettings(.speechRecognition)
            return
        }
        SFSpeechRecognizer.requestAuthorization { [weak self] _ in
            Task { @MainActor in
                self?.refresh()
            }
        }
    }

    func requestAccessibility() {
        let promptKey = "AXTrustedCheckOptionPrompt" as CFString
        let options = [promptKey: true] as CFDictionary
        _ = AXIsProcessTrustedWithOptions(options)
        openSystemSettings(.accessibility)
    }

    func requestInputMonitoring() {
        _ = CGRequestListenEventAccess()
        openSystemSettings(.inputMonitoring)
    }

    private func openSystemSettings(_ pane: SystemSettingsPane) {
        guard let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?\(pane.rawValue)") else {
            return
        }
        NSWorkspace.shared.open(url)
    }

    private static func currentMicrophoneStatus() -> PermissionStatus {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            .granted
        case .notDetermined:
            .undetermined
        case .denied, .restricted:
            .denied
        @unknown default:
            .denied
        }
    }

    private static func currentSpeechStatus() -> PermissionStatus {
        switch SFSpeechRecognizer.authorizationStatus() {
        case .authorized:
            .granted
        case .notDetermined:
            .undetermined
        case .denied, .restricted:
            .denied
        @unknown default:
            .denied
        }
    }
}
