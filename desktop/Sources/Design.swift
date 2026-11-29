import SwiftUI

extension Color {
    static let paper = Color(red: 0.967, green: 0.964, blue: 0.943)
    static let ink = Color(red: 0.085, green: 0.16, blue: 0.14)
    static let pine = Color(red: 0.12, green: 0.36, blue: 0.28)
    static let quiet = Color(red: 0.32, green: 0.38, blue: 0.34)
    static let mist = Color(red: 0.90, green: 0.92, blue: 0.88)
    static let pear = Color(red: 0.81, green: 0.91, blue: 0.54)
}

enum LabLayout {
    static let pageInset: CGFloat = 24
    static let contentWidth: CGFloat = 1200
    static let panelInset: CGFloat = 20
    static let panelGap: CGFloat = 16
    static let inspectorWidth: CGFloat = 246
}

extension View {
    func labPageWidth() -> some View {
        padding(.horizontal, LabLayout.pageInset)
            .frame(maxWidth: LabLayout.contentWidth)
            .frame(maxWidth: .infinity)
    }

    func labPanel() -> some View {
        background(.white.opacity(0.9), in: RoundedRectangle(cornerRadius: 14))
            .overlay(RoundedRectangle(cornerRadius: 14).strokeBorder(Color.ink.opacity(0.10)).allowsHitTesting(false))
    }
}

struct Mark: View {
    var body: some View {
        Canvas { ctx, size in
            let w = size.width, h = size.height
            for (i, v) in [0.26, 0.50, 0.74].enumerated() {
                var p = Path()
                p.move(to: CGPoint(x: w * 0.18, y: h * (v + 0.08)))
                p.addQuadCurve(to: CGPoint(x: w * 0.50, y: h * v),
                               control: CGPoint(x: w * 0.36, y: h * (v + 0.10)))
                p.addQuadCurve(to: CGPoint(x: w * 0.82, y: h * (v - 0.08)),
                               control: CGPoint(x: w * 0.67, y: h * (v - 0.13)))
                ctx.stroke(p, with: .color(i == 1 ? .white : .pear), style: StrokeStyle(lineWidth: w * 0.075, lineCap: .round))
            }
        }.padding(3).background(Color.pine, in: RoundedRectangle(cornerRadius: 10))
    }
}

// A perspective wireframe in the model header.
struct Terrain: View {
    var body: some View {
        Canvas { ctx, size in
            let w = size.width, h = size.height
            func point(_ x: Double, _ z: Double) -> CGPoint {
                let peak = exp(-pow((x - 0.52 + 0.10 * sin(z * 6)) * 3.3, 2) - pow((z - 0.47) * 1.9, 2))
                let ridge = exp(-pow((x - 0.83) * 6, 2)) * (0.35 + z * 0.42)
                return CGPoint(x: w * (x * 1.18 - 0.22 + z * 0.28),
                               y: h * (0.53 + z * 0.60 - 0.69 * peak - 0.30 * ridge + 0.025 * sin(x * 15 + z * 8)))
            }
            for row in 0...36 {
                var line = Path()
                for col in 0...100 {
                    let pt = point(Double(col) / 100, Double(row) / 36)
                    if col == 0 { line.move(to: pt) } else { line.addLine(to: pt) }
                }
                ctx.stroke(line, with: .color(.pear.opacity(0.35 + 0.42 * Double(row) / 36)), lineWidth: 0.8)
            }
            for col in 0...36 {
                var line = Path()
                for row in 0...60 {
                    let pt = point(Double(col) / 36, Double(row) / 60)
                    if row == 0 { line.move(to: pt) } else { line.addLine(to: pt) }
                }
                ctx.stroke(line, with: .color(.pear.opacity(0.19)), lineWidth: 0.65)
            }
        }.accessibilityHidden(true)
    }
}

struct Card<Content: View>: View {
    var title: String
    var icon: String
    @ViewBuilder var content: () -> Content
    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 8) {
                Image(systemName: icon).frame(width: 18)
                Text(title)
            }.font(.system(size: 15, weight: .semibold)).foregroundStyle(Color.ink)
            content()
        }.padding(LabLayout.panelInset).frame(maxWidth: .infinity, alignment: .leading)
        .labPanel()
    }
}

struct ActionStyle: ButtonStyle {
    @Environment(\.isEnabled) private var enabled
    var primary = false
    func makeBody(configuration: Configuration) -> some View {
        configuration.label.font(.system(size: 13, weight: .semibold))
            .padding(.horizontal, 12).frame(minHeight: 32)
            .foregroundStyle(primary ? Color.white : Color.pine)
            .background(primary ? Color.pine : Color.mist, in: RoundedRectangle(cornerRadius: 8))
            .opacity(enabled ? (configuration.isPressed ? 0.66 : 1) : 0.52)
    }
}
