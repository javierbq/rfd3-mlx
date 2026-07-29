// swift-tools-version:6.0
//
// Root manifest for javierbq/rfd3-mlx, exposing RFD3Kit — on-device RFdiffusion3 binder design
// in mlx-swift.
//
// WHY THE MANIFEST IS AT THE REPO ROOT. SPM has no subdirectory support for git dependencies: the
// manifest must sit at the root of the referenced repository. While it lived at `RFD3Kit/`, this
// package could only be consumed as a local `.package(path:)`, which cannot be checked in — it
// breaks CI, a second checkout, and the release/notarization and MAS archive flows, all of which
// build from a clean clone. Hosts (RayMol) now depend on the repo URL directly.
//
// There is deliberately ONE manifest. The previous `RFD3Kit/Package.swift` was removed rather than
// kept alongside this file: two manifests describing the same sources drift, and the engine sources
// in this repo are already duplicated once (RFD3Kit/Sources/RFD3Kit and swift/Sources/RFD3Core are
// byte-identical), which is enough duplication to keep in sync by hand.
//
// `swift/` is a separate, self-contained package (the parity harness + generator CLI) and is not
// referenced here; build it with `cd swift && swift build`.
//
// Run the tests from the repo root: `swift test`. The end-to-end and golden tests are gated on
// RFD3_PACK and RFD3_TEST_PDB; see RFD3Kit/README.md. Note that any `xcodebuild` of a host linking
// this package needs `-skipPackagePluginValidation -skipMacroValidation` (mlx-swift's CudaBuild
// prebuild plugin trips non-interactive validation).
import PackageDescription

let package = Package(
    name: "RFD3Kit",
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: [
        .library(name: "RFD3Kit", targets: ["RFD3Kit"]),
    ],
    dependencies: [
        // Transitive heavy dependency: MLX (Metal kernels + Cmlx). Source-built + SPM-cached.
        //
        // PINNED EXACT, AND THAT PIN IS SHARED. MPNNKit (javierbq/proteinmpnn-mlx) and the Boltz
        // MLX port pin the same exact version. `exact:` has no consumer-side override, and
        // proteinmpnn-mlx currently has exactly one usable tag, so if any one of the three repos
        // bumps mlx-swift independently, resolution fails outright and the host app will not
        // build at all. Bump all three together and re-tag, or move the three to a shared
        // `.upToNextMinor` with a single owning repo.
        .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.31.6"),
    ],
    targets: [
        .target(
            name: "RFD3Kit",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
            ],
            path: "RFD3Kit/Sources/RFD3Kit"
        ),
        .testTarget(
            name: "RFD3KitTests",
            dependencies: ["RFD3Kit", .product(name: "MLX", package: "mlx-swift")],
            path: "RFD3Kit/Tests/RFD3KitTests"
        ),
    ]
)
