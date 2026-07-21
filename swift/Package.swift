// swift-tools-version: 5.9
import PackageDescription

// RFD3 in MLX-Swift — transcription of the validated Python MLX port (../mlx_port).
// Same Metal backend as Python MLX; parity checked against golden vectors exported
// from the PyTorch oracle (weights/swift_fixture.safetensors).
//
//   swift run -c release rfd3-parity <weights_dir>   # validates on this Mac
//   (iOS app: add this package to an Xcode iOS App target — see ../PLAN.md)
let package = Package(
    name: "RFD3",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "RFD3Core", targets: ["RFD3Core"]),
        .executable(name: "rfd3-parity", targets: ["rfd3-parity"]),
        .executable(name: "rfd3-gen", targets: ["rfd3-gen"]),
        .executable(name: "rfd3-featurize", targets: ["rfd3-featurize"]),
        .executable(name: "rfd3-bench", targets: ["rfd3-bench"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.18.0"),
    ],
    targets: [
        .target(
            name: "RFD3Core",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ]),
        .executableTarget(name: "rfd3-parity", dependencies: ["RFD3Core"]),
        .executableTarget(name: "rfd3-gen", dependencies: ["RFD3Core"]),
        .executableTarget(name: "rfd3-featurize", dependencies: ["RFD3Core"]),
        .executableTarget(name: "rfd3-bench", dependencies: ["RFD3Core"]),
    ]
)
