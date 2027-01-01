import AppKit
import CoreGraphics

/// Renders Localmoco's monochrome macOS menu bar template icons matching
/// `docs/design/brand/MenuBarIdleTemplate.svg` (B1/B4) and
/// `docs/design/brand/MenuBarActiveTemplate.svg` (B3).
@MainActor
enum MenuBarIcon {
    private static let idleImage: NSImage = render(isActive: false)
    private static let activeImage: NSImage = render(isActive: true)

    static func image(isActive: Bool) -> NSImage {
        isActive ? activeImage : idleImage
    }

    private static func render(isActive: Bool) -> NSImage {
        let size = NSSize(width: 18, height: 18)
        let image = NSImage(size: size, flipped: true) { _ in
            guard let ctx = NSGraphicsContext.current?.cgContext else { return false }
            ctx.setAllowsAntialiasing(true)
            ctx.setShouldAntialias(true)

            if isActive {
                drawActiveSolidCutout(in: ctx)
            } else {
                drawIdleOutlinedKeycap(in: ctx)
            }
            return true
        }
        image.isTemplate = true
        return image
    }

    /// B1/B4 — Outlined rounded-square keycap with edge-to-edge asymmetric double-peak wave
    /// and subtle upper-right status dot echoing the Steel Pulse Key LED.
    private static func drawIdleOutlinedKeycap(in ctx: CGContext) {
        let frameRect = CGRect(x: 1.75, y: 1.75, width: 14.5, height: 14.5)
        let framePath = CGPath(roundedRect: frameRect, cornerWidth: 3.4, cornerHeight: 3.4, transform: nil)

        ctx.setStrokeColor(NSColor.black.cgColor)
        ctx.setLineWidth(1.35)
        ctx.setLineCap(.round)
        ctx.setLineJoin(.round)

        ctx.addPath(framePath)
        ctx.strokePath()

        ctx.addPath(wavePath(startX: 1.85, endX: 16.15))
        ctx.strokePath()

        let dotRect = CGRect(x: 13.75 - 0.85, y: 4.35 - 0.85, width: 1.7, height: 1.7)
        ctx.setFillColor(NSColor.black.cgColor)
        ctx.fillEllipse(in: dotRect)
    }

    /// B3 — Solid filled rounded-square keycap with the asymmetric double-peak wave
    /// knocked out cleanly in negative space for high-contrast active dictation feedback.
    private static func drawActiveSolidCutout(in ctx: CGContext) {
        let keyRect = CGRect(x: 1.5, y: 1.5, width: 15.0, height: 15.0)
        let keyPath = CGPath(roundedRect: keyRect, cornerWidth: 3.5, cornerHeight: 3.5, transform: nil)

        ctx.setFillColor(NSColor.black.cgColor)
        ctx.addPath(keyPath)
        ctx.fillPath()

        ctx.saveGState()
        ctx.setBlendMode(.clear)
        ctx.setLineWidth(1.65)
        ctx.setLineCap(.round)
        ctx.setLineJoin(.round)
        ctx.addPath(wavePath(startX: 1.0, endX: 17.0))
        ctx.strokePath()
        ctx.restoreGState()
    }

    private static func wavePath(startX: CGFloat, endX: CGFloat) -> CGPath {
        let path = CGMutablePath()
        path.move(to: CGPoint(x: startX, y: 9.65))
        path.addLine(to: CGPoint(x: 4.25, y: 9.65))
        path.addCurve(
            to: CGPoint(x: 6.35, y: 6.45),
            control1: CGPoint(x: 5.05, y: 9.65),
            control2: CGPoint(x: 5.45, y: 6.45)
        )
        path.addCurve(
            to: CGPoint(x: 8.75, y: 12.65),
            control1: CGPoint(x: 7.25, y: 6.45),
            control2: CGPoint(x: 7.85, y: 12.65)
        )
        path.addCurve(
            to: CGPoint(x: 11.45, y: 4.85),
            control1: CGPoint(x: 9.65, y: 12.65),
            control2: CGPoint(x: 10.45, y: 4.85)
        )
        path.addCurve(
            to: CGPoint(x: 13.85, y: 9.65),
            control1: CGPoint(x: 12.45, y: 4.85),
            control2: CGPoint(x: 12.95, y: 9.65)
        )
        path.addLine(to: CGPoint(x: endX, y: 9.65))
        return path
    }
}
