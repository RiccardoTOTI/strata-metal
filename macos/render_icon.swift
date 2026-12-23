// macos/render_icon.swift — Headless CoreGraphics generator for Strata-Metal AppIcon.iconset.
// Zero WindowServer dependency; works identically on local Macs and GitHub Actions macOS runners.
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

func rgba(_ hex: UInt32, _ alpha: CGFloat = 1.0) -> CGColor {
    let r = CGFloat((hex >> 16) & 0xFF) / 255.0
    let g = CGFloat((hex >> 8) & 0xFF) / 255.0
    let b = CGFloat(hex & 0xFF) / 255.0
    return CGColor(srgbRed: r, green: g, blue: b, alpha: alpha)
}

func makeRoundedRect(rect: CGRect, radius: CGFloat) -> CGPath {
    let path = CGMutablePath()
    path.addRoundedRect(in: rect, cornerWidth: radius, cornerHeight: radius)
    return path
}

func renderIcon(size: Int) -> CGImage {
    let s = CGFloat(size)
    let scale = s / 64.0
    let cs = CGColorSpace(name: CGColorSpace.sRGB)!
    let ctx = CGContext(
        data: nil,
        width: size,
        height: size,
        bitsPerComponent: 8,
        bytesPerRow: 0,
        space: cs,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    )!

    // Flip Y so coordinates match our 64×64 SVG design (top-left origin).
    ctx.translateBy(x: 0, y: s)
    ctx.scaleBy(x: scale, y: -scale)
    ctx.setAllowsAntialiasing(true)
    ctx.setShouldAntialias(true)

    // Outer anodized obsidian squircle badge
    let badgeRect = CGRect(x: 2.5, y: 2.5, width: 59, height: 59)
    let badgePath = makeRoundedRect(rect: badgeRect, radius: 14.5)

    ctx.saveGState()
    ctx.addPath(badgePath)
    ctx.clip()
    let bgGrad = CGGradient(
        colorsSpace: cs,
        colors: [rgba(0x172033), rgba(0x0D121C), rgba(0x090C12)] as CFArray,
        locations: [0.0, 0.55, 1.0]
    )!
    ctx.drawLinearGradient(bgGrad, start: CGPoint(x: 8, y: 6), end: CGPoint(x: 56, y: 58), options: [])
    ctx.restoreGState()

    // Rim stroke gradient (cobalt -> indigo -> copper)
    ctx.saveGState()
    let rimPath = badgePath.copy(strokingWithWidth: 2.0, lineCap: .round, lineJoin: .round, miterLimit: 4)
    ctx.addPath(rimPath)
    ctx.clip()
    let rimGrad = CGGradient(
        colorsSpace: cs,
        colors: [rgba(0x38BDF8, 0.78), rgba(0x818CF8, 0.36), rgba(0xF97316, 0.62)] as CFArray,
        locations: [0.0, 0.5, 1.0]
    )!
    ctx.drawLinearGradient(rimGrad, start: CGPoint(x: 6, y: 4), end: CGPoint(x: 58, y: 60), options: [])
    ctx.restoreGState()

    // Subtle silicon-die inner hairline
    ctx.saveGState()
    ctx.addPath(makeRoundedRect(rect: CGRect(x: 7, y: 7, width: 50, height: 50), radius: 11))
    ctx.setStrokeColor(rgba(0x38BDF8, 0.14))
    ctx.setLineWidth(1.0)
    ctx.strokePath()
    ctx.restoreGState()

    // Layered geometric "M" strata chevron
    let mPath = CGMutablePath()
    mPath.move(to: CGPoint(x: 13.5, y: 46))
    mPath.addLine(to: CGPoint(x: 13.5, y: 21.5))
    mPath.addLine(to: CGPoint(x: 20, y: 17.5))
    mPath.addLine(to: CGPoint(x: 32, y: 26.8))
    mPath.addLine(to: CGPoint(x: 44, y: 17.5))
    mPath.addLine(to: CGPoint(x: 50.5, y: 21.5))
    mPath.addLine(to: CGPoint(x: 50.5, y: 46))
    mPath.addLine(to: CGPoint(x: 43.5, y: 46))
    mPath.addLine(to: CGPoint(x: 43.5, y: 27.6))
    mPath.addLine(to: CGPoint(x: 32, y: 36.2))
    mPath.addLine(to: CGPoint(x: 20.5, y: 27.6))
    mPath.addLine(to: CGPoint(x: 20.5, y: 46))
    mPath.closeSubpath()

    ctx.saveGState()
    ctx.addPath(mPath)
    ctx.clip()
    let cobaltGrad = CGGradient(
        colorsSpace: cs,
        colors: [rgba(0x7DD3FC), rgba(0x38BDF8), rgba(0x818CF8)] as CFArray,
        locations: [0.0, 0.45, 1.0]
    )!
    ctx.drawLinearGradient(cobaltGrad, start: CGPoint(x: 12, y: 14), end: CGPoint(x: 52, y: 50), options: [])
    ctx.restoreGState()

    // Molten-copper core die diamond
    let dPath = CGMutablePath()
    dPath.move(to: CGPoint(x: 32, y: 39.2))
    dPath.addLine(to: CGPoint(x: 40.4, y: 45.2))
    dPath.addLine(to: CGPoint(x: 32, y: 50.8))
    dPath.addLine(to: CGPoint(x: 23.6, y: 45.2))
    dPath.closeSubpath()

    ctx.saveGState()
    ctx.addPath(dPath)
    ctx.clip()
    let copperGrad = CGGradient(
        colorsSpace: cs,
        colors: [rgba(0xFBBF24), rgba(0xF97316), rgba(0xEA580C)] as CFArray,
        locations: [0.0, 0.55, 1.0]
    )!
    ctx.drawLinearGradient(copperGrad, start: CGPoint(x: 22, y: 38), end: CGPoint(x: 42, y: 51), options: [])
    ctx.restoreGState()

    // Top metallic specular glint
    ctx.saveGState()
    ctx.move(to: CGPoint(x: 20, y: 17.5))
    ctx.addLine(to: CGPoint(x: 32, y: 26.8))
    ctx.addLine(to: CGPoint(x: 44, y: 17.5))
    ctx.setStrokeColor(rgba(0xE0F2FE, 0.62))
    ctx.setLineWidth(1.3)
    ctx.setLineCap(.round)
    ctx.setLineJoin(.round)
    ctx.strokePath()
    ctx.restoreGState()

    return ctx.makeImage()!
}

func writePNG(_ image: CGImage, to url: URL) throws {
    guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
        throw NSError(domain: "render_icon", code: 1, userInfo: [NSLocalizedDescriptionKey: "Cannot create PNG destination"])
    }
    CGImageDestinationAddImage(dest, image, nil)
    guard CGImageDestinationFinalize(dest) else {
        throw NSError(domain: "render_icon", code: 2, userInfo: [NSLocalizedDescriptionKey: "Failed to write PNG"])
    }
}

let args = CommandLine.arguments
guard args.count >= 2 else {
    fputs("Usage: render_icon.swift <out.iconset> [--preview <path.png>]\n", stderr)
    exit(1)
}

let iconsetURL = URL(fileURLWithPath: args[1], isDirectory: true)
var previewPath: String? = nil
if args.count >= 4 && args[2] == "--preview" {
    previewPath = args[3]
}

do {
    try FileManager.default.createDirectory(at: iconsetURL, withIntermediateDirectories: true)
    let specs: [(String, Int)] = [
        ("icon_16x16.png", 16),
        ("icon_16x16@2x.png", 32),
        ("icon_32x32.png", 32),
        ("icon_32x32@2x.png", 64),
        ("icon_128x128.png", 128),
        ("icon_128x128@2x.png", 256),
        ("icon_256x256.png", 256),
        ("icon_256x256@2x.png", 512),
        ("icon_512x512.png", 512),
        ("icon_512x512@2x.png", 1024),
    ]
    var cached: [Int: CGImage] = [:]
    for (name, px) in specs {
        let img = cached[px] ?? renderIcon(size: px)
        cached[px] = img
        try writePNG(img, to: iconsetURL.appendingPathComponent(name))
    }
    if let p = previewPath {
        let img = cached[512] ?? renderIcon(size: 512)
        try writePNG(img, to: URL(fileURLWithPath: p))
    }
    print("Generated iconset at \(iconsetURL.path)")
} catch {
    fputs("ERROR: \(error)\n", stderr)
    exit(1)
}
