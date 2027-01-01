// swift-tools-version: 6.0
import Foundation
import PackageDescription

let packageDir = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
let repoRoot = packageDir.deletingLastPathComponent().deletingLastPathComponent()

// Link the exact `.a` archive (not `-llocalmoco_ffi`, which would prefer `.dylib` on macOS).
// Set `LOCALMOCO_FFI_PROFILE=release` when building release Swift binaries.
let requestedProfile = ProcessInfo.processInfo.environment["LOCALMOCO_FFI_PROFILE"] ?? "debug"
let primaryStaticLib = repoRoot
    .appendingPathComponent("target")
    .appendingPathComponent(requestedProfile)
    .appendingPathComponent("liblocalmoco_ffi.a")
    .path
let fallbackProfile = requestedProfile == "release" ? "debug" : "release"
let fallbackStaticLib = repoRoot
    .appendingPathComponent("target")
    .appendingPathComponent(fallbackProfile)
    .appendingPathComponent("liblocalmoco_ffi.a")
    .path
let staticLibPath = FileManager.default.fileExists(atPath: primaryStaticLib)
    ? primaryStaticLib
    : (FileManager.default.fileExists(atPath: fallbackStaticLib) ? fallbackStaticLib : primaryStaticLib)
let swiftPMInfoPlistPath = packageDir
    .appendingPathComponent("Resources")
    .appendingPathComponent("SwiftPM-Info.plist")
    .path

let package = Package(
    name: "LocalmocoApp",
    platforms: [
        .macOS(.v14),
    ],
    products: [
        .executable(name: "Localmoco", targets: ["LocalmocoApp"]),
    ],
    targets: [
        .target(
            name: "CLocalmocoFFI",
            path: "Sources/CLocalmocoFFI",
            publicHeadersPath: "include"
        ),
        .executableTarget(
            name: "LocalmocoApp",
            dependencies: ["CLocalmocoFFI"],
            path: "Sources/LocalmocoApp",
            linkerSettings: [
                .unsafeFlags([
                    staticLibPath,
                    "-Xlinker", "-sectcreate",
                    "-Xlinker", "__TEXT",
                    "-Xlinker", "__info_plist",
                    "-Xlinker", swiftPMInfoPlistPath,
                ]),
            ]
        ),
    ]
)
