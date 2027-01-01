import AppKit
import SwiftUI

/// Non-activating floating pill HUD that appears over full-screen Spaces
/// without stealing keyboard focus from the user's active application.
@MainActor
final class FloatingPillPanel: NSPanel {
    init() {
        super.init(
            contentRect: NSRect(x: 0, y: 0, width: 180, height: 38),
            styleMask: [.nonactivatingPanel, .borderless],
            backing: .buffered,
            defer: false
        )

        isFloatingPanel = true
        level = .floating
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]
        isOpaque = false
        backgroundColor = .clear
        hasShadow = true
        hidesOnDeactivate = false

        contentView = NSHostingView(rootView: PillHUDView())
    }

    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }

    func showCenteredNearBottom() {
        guard let screen = NSScreen.main ?? NSScreen.screens.first else { return }
        let visible = screen.visibleFrame
        let x = visible.midX - frame.width / 2
        let y = visible.minY + 32
        setFrameOrigin(NSPoint(x: x, y: y))
        orderFrontRegardless()
    }
}

private struct PillHUDView: View {
    var body: some View {
        HStack(spacing: 8) {
            Circle()
                .fill(.orange)
                .frame(width: 8, height: 8)
            Text("Localmoco ready")
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(.primary)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .background(.ultraThinMaterial, in: Capsule())
    }
}
