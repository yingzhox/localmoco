import SwiftUI

/// 60fps Liquid Mercury Ribbon visualizer driven by live audio RMS amplitude.
///
/// Pauses its `TimelineView` completely when `isActive == false` so idle CPU/GPU usage stays at 0%.
struct LiquidMercuryRibbonView: View {
    let palette: FinishPalette
    /// Normalized audio amplitude in `0.0...1.0`.
    let amplitude: Double
    /// Pauses the 60fps animation timer when `false` (e.g., HUD hidden or idle).
    var isActive: Bool = true
    /// When `true`, settles into a calm low-amplitude ripple while local cleanup finishes.
    var isFinalizing: Bool = false

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 60.0, paused: !isActive)) { timeline in
            let time = timeline.date.timeIntervalSinceReferenceDate
            Canvas { context, size in
                drawRibbons(in: &context, size: size, time: time)
            }
        }
        .accessibilityHidden(true)
    }

    private func drawRibbons(in context: inout GraphicsContext, size: CGSize, time: TimeInterval) {
        let width = size.width
        let height = size.height
        guard width > 2, height > 2 else { return }

        let midY = height / 2.0
        let cadence = 0.55 + 0.45 * sin(time * 2.4)
        let energy: Double = if !isActive {
            0.03
        } else if isFinalizing {
            0.14
        } else {
            max(0.04, min(1.0, amplitude * (0.65 + 0.35 * cadence)))
        }

        let layers: [(color: Color, freq: Double, speed: Double, amp: Double, lineWidth: CGFloat, opacity: Double)] = [
            (palette.ribbonDeep, 2.1, 2.6, 0.42, 2.2, 0.42),
            (palette.ribbonMid, 3.0, -3.3, 0.34, 1.5, 0.78),
            (palette.ribbonHighlight, 3.9, 4.2, 0.22, 1.05, 0.96),
        ]

        context.blendMode = .plusLighter

        for (index, layer) in layers.enumerated() {
            var path = Path()
            let step: CGFloat = 2.0
            var x: CGFloat = 0
            while x <= width {
                let u = Double(x / width)
                let envelope = pow(sin(u * .pi), 1.75)
                let phase = u * .pi * 2.0 * layer.freq + time * layer.speed + Double(index) * 1.1
                let carrier = cos(u * .pi * 1.45 - time * 1.4)
                let y = midY + CGFloat(sin(phase) * carrier * Double(height) * layer.amp * energy * envelope)

                if x == 0 {
                    path.move(to: CGPoint(x: x, y: y))
                } else {
                    path.addLine(to: CGPoint(x: x, y: y))
                }
                x += step
            }

            context.stroke(
                path,
                with: .color(layer.color.opacity(layer.opacity)),
                style: StrokeStyle(lineWidth: layer.lineWidth, lineCap: .round, lineJoin: .round)
            )
        }
    }
}
