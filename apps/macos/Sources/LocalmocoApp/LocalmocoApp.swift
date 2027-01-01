import AppKit
import SwiftUI

private enum WindowID {
    static let settings = "settings"
}

@main
struct LocalmocoApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @Environment(\.openWindow) private var openWindow

    var body: some Scene {
        MenuBarExtra("Localmoco", systemImage: "waveform") {
            Text("Localmoco · \(appDelegate.appState.privacyStatusLabel)")
                .font(.caption)

            Divider()

            Button("Toggle Dictation HUD") {
                appDelegate.toggleHUD()
            }
            .keyboardShortcut("d")

            #if DEBUG
            Menu("Preview HUD State") {
                Button("Listening") {
                    appDelegate.previewHUDState(.listening(elapsedSeconds: 2.4, appName: "Cursor"), amplitude: 0.68)
                }
                Button("Streaming + Context") {
                    appDelegate.previewHUDState(
                        .streaming(
                            partialText: "Let's ship the local audio pipeline before Friday…",
                            appName: "Cursor"
                        ),
                        amplitude: 0.72
                    )
                }
                Button("Refining Locally") {
                    appDelegate.previewHUDState(.finalizing, amplitude: 0.25)
                }
                Button("Inserted Confirmation") {
                    appDelegate.previewHUDState(.inserted(appName: "Cursor", latencyMs: 268), amplitude: 0.0, autoDismiss: 1.1)
                }
                Button("Privacy-Locked (Ghostty)") {
                    appDelegate.previewHUDState(.privacyLocked(appName: "Ghostty"), amplitude: 0.60)
                }
            }
            #endif

            Divider()

            Button("Settings…") {
                openWindow(id: WindowID.settings)
                NSApp.activate(ignoringOtherApps: true)
            }
            .keyboardShortcut(",")

            Button("Quit Localmoco") {
                NSApplication.shared.terminate(nil)
            }
            .keyboardShortcut("q")
        }

        Window("Localmoco Settings", id: WindowID.settings) {
            SettingsView(appState: appDelegate.appState)
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 780, height: 520)
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    let appState = LocalmocoAppState()
    private var hudPanel: FloatingPillPanel?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)
    }

    func toggleHUD() {
        if let panel = hudPanel, panel.isVisible {
            panel.hide()
            appState.isHUDVisible = false
            appState.hudState = .idle
            appState.liveAmplitude = 0.0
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

    private func showHUD(autoDismiss: Double?) {
        let panel = hudPanel ?? FloatingPillPanel(appState: appState)
        hudPanel = panel
        appState.isHUDVisible = true
        panel.show(placement: appState.hudPlacement, autoDismissAfter: autoDismiss)
    }
}
