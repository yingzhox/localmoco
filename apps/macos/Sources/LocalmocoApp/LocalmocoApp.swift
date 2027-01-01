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
        MenuBarExtra {
            let coordinator = appDelegate.coordinator
            let appState = coordinator.appState

            Text("Localmoco · \(appState.privacyStatusLabel)")
                .font(.caption)

            if appState.isHotkeyActive {
                Text("Push-to-Talk: Hold \(appState.pushToTalkLabel)")
                    .font(.caption)
            } else {
                Button("Enable Global Hotkey Permissions…") {
                    openSettings(tab: .privacy)
                }
            }

            Divider()

            Button("Toggle Dictation HUD") {
                coordinator.toggleHUD()
            }
            .keyboardShortcut("d")

            #if DEBUG
            Menu("Preview HUD State") {
                Button("Listening") {
                    coordinator.previewHUDState(.listening(elapsedSeconds: 2.4, appName: "Cursor"), amplitude: 0.68)
                }
                Button("Streaming + Context") {
                    coordinator.previewHUDState(
                        .streaming(
                            partialText: "Let's ship the local audio pipeline before Friday…",
                            appName: "Cursor"
                        ),
                        amplitude: 0.72
                    )
                }
                Button("Refining Locally") {
                    coordinator.previewHUDState(.finalizing, amplitude: 0.25)
                }
                Button("Inserted Confirmation") {
                    coordinator.previewHUDState(.inserted(appName: "Cursor", latencyMs: 268), amplitude: 0.0, autoDismiss: 1.1)
                }
                Button("Privacy-Locked (Ghostty)") {
                    coordinator.previewHUDState(.privacyLocked(appName: "Ghostty"), amplitude: 0.60)
                }
            }
            #endif

            Divider()

            Button("Settings…") {
                openSettings()
            }
            .keyboardShortcut(",")

            Button("Quit Localmoco") {
                NSApplication.shared.terminate(nil)
            }
            .keyboardShortcut("q")
        } label: {
            let isActive = appDelegate.coordinator.appState.isMenuBarActive
            Image(nsImage: MenuBarIcon.image(isActive: isActive))
                .accessibilityLabel(isActive ? "Localmoco (Dictating)" : "Localmoco")
        }

        Window("Localmoco Settings", id: WindowID.settings) {
            SettingsView(
                appState: appDelegate.coordinator.appState,
                permissions: appDelegate.coordinator.permissions,
                onRetryHotkey: {
                    _ = appDelegate.coordinator.startHotkeyMonitoring()
                }
            )
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 780, height: 520)
    }

    private func openSettings(tab: SettingsTab? = nil) {
        if let tab {
            appDelegate.coordinator.appState.selectedSettingsTab = tab
        }
        openWindow(id: WindowID.settings)
        NSApp.activate(ignoringOtherApps: true)
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    let coordinator: DictationCoordinator

    override init() {
        let appState = LocalmocoAppState()
        let permissions = PermissionsManager()
        self.coordinator = DictationCoordinator(appState: appState, permissions: permissions)
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)
        _ = coordinator.startHotkeyMonitoring()
    }

    func applicationWillTerminate(_ notification: Notification) {
        coordinator.stopAll()
        coordinator.appState.flushPersistence()
    }
}
