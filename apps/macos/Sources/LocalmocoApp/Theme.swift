import SwiftUI

/// Concrete color tokens for a metallic dark-theme finish.
struct FinishPalette: Sendable {
    let canvasBackground: Color
    let groupBackground: Color
    let hairlineBorder: Color
    let strongBorder: Color
    let textPrimary: Color
    let textSecondary: Color
    let textMuted: Color
    let accentFill: Color
    let activeSidebarPill: Color
    let statusVerified: Color
    let statusWarning: Color
    let statusError: Color
    let ribbonHighlight: Color
    let ribbonMid: Color
    let ribbonDeep: Color
}

/// Metallic dark-theme finish options for Localmoco (non-AI, instrument-grade restraint).
enum SteelFinish: String, CaseIterable, Identifiable, Sendable {
    case brushedSteel = "Brushed Steel"
    case liquidSilver = "Liquid Silver"

    var id: String { rawValue }

    var palette: FinishPalette {
        switch self {
        case .brushedSteel:
            FinishPalette(
                canvasBackground: Color(red: 0.071, green: 0.078, blue: 0.094),
                groupBackground: Color.white.opacity(0.036),
                hairlineBorder: Color.white.opacity(0.08),
                strongBorder: Color.white.opacity(0.14),
                textPrimary: Color(red: 0.937, green: 0.949, blue: 0.965),
                textSecondary: Color(red: 0.627, green: 0.655, blue: 0.706),
                textMuted: Color(red: 0.416, green: 0.443, blue: 0.494),
                accentFill: Color(red: 0.843, green: 0.875, blue: 0.922),
                activeSidebarPill: Color.white.opacity(0.11),
                statusVerified: Color(red: 0.420, green: 0.710, blue: 0.573),
                statusWarning: Color(red: 0.898, green: 0.635, blue: 0.404),
                statusError: Color(red: 0.898, green: 0.451, blue: 0.451),
                ribbonHighlight: Color(red: 0.965, green: 0.976, blue: 0.988),
                ribbonMid: Color(red: 0.714, green: 0.761, blue: 0.831),
                ribbonDeep: Color(red: 0.431, green: 0.486, blue: 0.569)
            )
        case .liquidSilver:
            FinishPalette(
                canvasBackground: Color(red: 0.071, green: 0.071, blue: 0.078),
                groupBackground: Color.white.opacity(0.035),
                hairlineBorder: Color.white.opacity(0.08),
                strongBorder: Color.white.opacity(0.14),
                textPrimary: Color(red: 0.953, green: 0.953, blue: 0.961),
                textSecondary: Color(red: 0.635, green: 0.635, blue: 0.667),
                textMuted: Color(red: 0.416, green: 0.416, blue: 0.447),
                accentFill: Color(red: 0.902, green: 0.902, blue: 0.922),
                activeSidebarPill: Color.white.opacity(0.11),
                statusVerified: Color(red: 0.420, green: 0.710, blue: 0.573),
                statusWarning: Color(red: 0.898, green: 0.635, blue: 0.404),
                statusError: Color(red: 0.898, green: 0.451, blue: 0.451),
                ribbonHighlight: Color.white,
                ribbonMid: Color(red: 0.769, green: 0.769, blue: 0.808),
                ribbonDeep: Color(red: 0.463, green: 0.463, blue: 0.502)
            )
        }
    }
}

/// Applies native macOS 26 Liquid Glass when available, falling back cleanly to
/// dark `.ultraThinMaterial` with a subtle optical top-specular rim on macOS 14–15.
struct LiquidGlassSurfaceModifier<S: InsettableShape>: ViewModifier {
    let shape: S
    let tintOpacity: Double
    let specularRim: Bool

    func body(content: Content) -> some View {
        #if compiler(>=6.2)
        if #available(macOS 26.0, *) {
            content
                .glassEffect(.regular, in: shape)
        } else {
            fallbackSurface(content)
        }
        #else
        fallbackSurface(content)
        #endif
    }

    private func fallbackSurface(_ content: Content) -> some View {
        content
            .background(.ultraThinMaterial, in: shape)
            .background(Color.black.opacity(tintOpacity), in: shape)
            .overlay(
                shape.strokeBorder(
                    LinearGradient(
                        colors: specularRim
                            ? [Color.white.opacity(0.24), Color.white.opacity(0.08), Color.white.opacity(0.12)]
                            : [Color.white.opacity(0.12), Color.white.opacity(0.06)],
                        startPoint: .top,
                        endPoint: .bottom
                    ),
                    lineWidth: 1
                )
            )
    }
}

extension View {
    func liquidGlassCapsule() -> some View {
        modifier(LiquidGlassSurfaceModifier(shape: Capsule(), tintOpacity: 0.30, specularRim: true))
    }

    func liquidGlassSidebar() -> some View {
        modifier(
            LiquidGlassSurfaceModifier(
                shape: RoundedRectangle(cornerRadius: 12, style: .continuous),
                tintOpacity: 0.24,
                specularRim: false
            )
        )
    }

    func settingsCard(palette: FinishPalette) -> some View {
        self
            .background(
                palette.groupBackground,
                in: RoundedRectangle(cornerRadius: 12, style: .continuous)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .strokeBorder(palette.hairlineBorder, lineWidth: 1)
            )
    }
}
