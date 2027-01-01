import AppKit
import SwiftUI

/// Non-activating floating pill HUD that appears over full-screen Spaces
/// without stealing keyboard focus from the user's active application.
@MainActor
final class FloatingPillPanel: NSPanel {
    private let hostingView: NSHostingView<PillHUDView>
    private var autoDismissTask: Task<Void, Never>?

    init(appState: LocalmocoAppState) {
        let rootView = PillHUDView(appState: appState)
        self.hostingView = NSHostingView(rootView: rootView)

        super.init(
            contentRect: NSRect(x: 0, y: 0, width: 320, height: 48),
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

        hostingView.wantsLayer = true
        hostingView.layer?.backgroundColor = NSColor.clear.cgColor
        contentView = hostingView
    }

    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }

    func show(
        placement: HUDPlacementOption,
        autoDismissAfter seconds: Double? = nil,
        onAutoDismiss: (@MainActor () -> Void)? = nil
    ) {
        autoDismissTask?.cancel()
        autoDismissTask = nil

        relayoutAndPosition(placement: placement)
        orderFrontRegardless()

        // Re-measure on the next run-loop tick so `@Observable` state updates
        // that were mutated right before `show(...)` get exact panel bounds.
        DispatchQueue.main.async { [weak self] in
            self?.relayoutAndPosition(placement: placement)
        }

        if let seconds {
            autoDismissTask = Task { [weak self] in
                try? await Task.sleep(for: .seconds(seconds))
                guard !Task.isCancelled else { return }
                self?.hide()
                onAutoDismiss?()
            }
        }
    }

    func hide() {
        autoDismissTask?.cancel()
        autoDismissTask = nil
        orderOut(nil)
    }

    private func relayoutAndPosition(placement: HUDPlacementOption) {
        hostingView.layoutSubtreeIfNeeded()
        let fittingSize = hostingView.fittingSize
        let width = max(180, min(560, fittingSize.width))
        let height = max(42, fittingSize.height)
        setContentSize(NSSize(width: width, height: height))

        guard let screen = NSScreen.main ?? NSScreen.screens.first else { return }

        let visible = screen.visibleFrame
        let x = visible.midX - frame.width / 2
        let y: CGFloat = switch placement {
        case .bottomCenter:
            visible.minY + 34
        case .topNotch:
            visible.maxY - frame.height - 10
        case .nearCursor:
            // Fallback to bottom-center until AXSelectedTextRange caret bounds are wired in M2b.
            visible.minY + 34
        }

        setFrameOrigin(NSPoint(x: x, y: y))
    }
}

private struct PillHUDView: View {
    let appState: LocalmocoAppState

    var body: some View {
        let palette = appState.finish.palette

        Group {
            switch appState.hudState {
            case .idle:
                HStack(spacing: 8) {
                    Circle()
                        .fill(palette.textMuted)
                        .frame(width: 7, height: 7)
                    Text("Hold \(appState.pushToTalkLabel) to dictate")
                        .font(.system(size: 13, weight: .regular))
                        .foregroundStyle(palette.textSecondary)
                }
                .padding(.horizontal, 16)
                .frame(height: 38)

            case let .listening(elapsedSeconds, appName):
                HStack(spacing: 12) {
                    Circle()
                        .fill(palette.ribbonHighlight)
                        .frame(width: 7, height: 7)
                    LiquidMercuryRibbonView(
                        palette: palette,
                        amplitude: appState.liveAmplitude,
                        isActive: appState.isHUDVisible
                    )
                    .frame(width: 104, height: 20)
                    Text(formatElapsed(elapsedSeconds))
                        .font(.system(size: 12, weight: .regular, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(palette.textSecondary)
                    appBadge(appName, palette: palette)
                }
                .padding(.horizontal, 16)
                .frame(height: 40)

            case let .streaming(partialText, appName):
                HStack(spacing: 12) {
                    LiquidMercuryRibbonView(
                        palette: palette,
                        amplitude: appState.liveAmplitude,
                        isActive: appState.isHUDVisible
                    )
                    .frame(width: 92, height: 20)

                    if appState.showLiveWordsInHUD {
                        Rectangle()
                            .fill(Color.white.opacity(0.16))
                            .frame(width: 1, height: 16)
                        Text(partialText)
                            .font(.system(size: 13, weight: .regular))
                            .foregroundStyle(palette.textPrimary)
                            .lineLimit(1)
                            .truncationMode(.head)
                            .frame(maxWidth: 280, alignment: .leading)
                    }

                    appBadge(appName, palette: palette)
                }
                .padding(.horizontal, 16)
                .frame(height: 42)

            case .finalizing:
                HStack(spacing: 10) {
                    LiquidMercuryRibbonView(
                        palette: palette,
                        amplitude: 0.25,
                        isActive: appState.isHUDVisible,
                        isFinalizing: true
                    )
                    .frame(width: 60, height: 18)
                    Text("Refining locally…")
                        .font(.system(size: 13, weight: .regular))
                        .foregroundStyle(palette.textSecondary)
                }
                .padding(.horizontal, 16)
                .frame(height: 40)

            case let .captured(appName, latencyMs):
                HStack(spacing: 8) {
                    Image(systemName: "waveform")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(palette.accentFill)
                    Text("Captured for \(appName)")
                        .font(.system(size: 13, weight: .regular))
                        .foregroundStyle(palette.textPrimary)
                    Text("\(latencyMs) ms")
                        .font(.system(size: 11.5, weight: .regular, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(palette.textMuted)
                }
                .padding(.horizontal, 16)
                .frame(height: 38)

            case let .inserted(appName, latencyMs):
                HStack(spacing: 8) {
                    Image(systemName: "checkmark")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(palette.statusVerified)
                    Text("Inserted into \(appName)")
                        .font(.system(size: 13, weight: .regular))
                        .foregroundStyle(palette.textPrimary)
                    Text("\(latencyMs) ms")
                        .font(.system(size: 11.5, weight: .regular, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(palette.textMuted)
                    Text("⌘Z to undo")
                        .font(.system(size: 11.5))
                        .foregroundStyle(palette.textMuted)
                }
                .padding(.horizontal, 16)
                .frame(height: 38)

            case let .privacyLocked(appName):
                HStack(spacing: 10) {
                    Image(systemName: "lock.shield.fill")
                        .font(.system(size: 12))
                        .foregroundStyle(palette.statusVerified)
                    LiquidMercuryRibbonView(
                        palette: palette,
                        amplitude: appState.liveAmplitude,
                        isActive: appState.isHUDVisible
                    )
                    .frame(width: 86, height: 19)
                    Text(appName)
                        .font(.system(size: 13, weight: .regular))
                        .foregroundStyle(palette.textPrimary)
                    Text("On-Device")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(palette.statusVerified)
                }
                .padding(.horizontal, 16)
                .frame(height: 40)
            }
        }
        .liquidGlassCapsule()
        .padding(4)
        .preferredColorScheme(.dark)
    }

    private func appBadge(_ name: String, palette: FinishPalette) -> some View {
        Text(name)
            .font(.system(size: 11.5, weight: .medium))
            .foregroundStyle(palette.textSecondary)
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(Color.white.opacity(0.08), in: Capsule())
    }

    private func formatElapsed(_ seconds: Double) -> String {
        let mins = Int(seconds) / 60
        let secs = seconds.truncatingRemainder(dividingBy: 60)
        return String(format: "%02d:%04.1f", mins, secs)
    }
}
