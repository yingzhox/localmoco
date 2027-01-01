// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "LocalmocoApp",
    platforms: [
        .macOS(.v14),
    ],
    products: [
        .executable(name: "Localmoco", targets: ["LocalmocoApp"]),
    ],
    targets: [
        .executableTarget(
            name: "LocalmocoApp",
            path: "Sources/LocalmocoApp"
        ),
    ]
)
