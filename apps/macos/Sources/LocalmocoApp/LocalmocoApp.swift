import AppKit
import SwiftUI

@main
struct LocalmocoApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate

    var body: some Scene {
        MenuBarExtra("Localmoco", systemImage: "waveform") {
            Button("Toggle Dictation HUD") {
                appDelegate.toggleHUD()
            }
            Divider()
            Button("Quit Localmoco") {
                NSApplication.shared.terminate(nil)
            }
            .keyboardShortcut("q")
        }
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    private var hudPanel: FloatingPillPanel?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)
    }

    func toggleHUD() {
        if let panel = hudPanel, panel.isVisible {
            panel.orderOut(nil)
            return
        }

        let panel = hudPanel ?? FloatingPillPanel()
        hudPanel = panel
        panel.showCenteredNearBottom()
    }
}
