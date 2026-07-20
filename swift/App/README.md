# RFD3 iOS app (scaffold)

A minimal SwiftUI app that runs the RFD3 mlx-swift generator **on-device** (iPad/iPhone GPU,
Metal). It loads the bundled weights + example features, runs the EDM sampler, and reports
wall-clock + backbone validity. No Python/PyTorch.

Files:
- `RFD3App.swift` — `@main` app.
- `ContentView.swift` — generate UI (timesteps/recycles steppers, results).
- `RFD3.entitlements` — `increased-memory-limit` (needed to hold the weights + activations).
- Project is generated from `../project.yml` with **XcodeGen** (not checked in).

## Build & run

```bash
cd swift
# 1. Bundle the model + example feats (git-ignored; large):
python ../mlx_port/export_swift_fixture.py          # -> ../weights/swift_fixture.safetensors
cp ../weights/rfd3_core.safetensors  Resources/     # 672 MB fp32 (int8 ~190 MB: future step)
cp ../weights/swift_fixture.safetensors Resources/   # example feats

# 2. Generate the Xcode project and open it:
xcodegen generate
open RFD3.xcodeproj
```

In Xcode:
1. Set your **Team** (Signing & Capabilities) — `project.yml` has a placeholder `DEVELOPMENT_TEAM`.
2. Add the **Increased Memory Limit** capability to the App ID (matches `RFD3.entitlements`).
3. Select a **physical device** (the Simulator has no real Metal GPU — MLX won't run there).
4. Run. Tap **Generate** (defaults: 200 steps × 2 recycle). First run compiles Metal kernels.

Expected: a valid 50-residue backbone (CA–CA ≈ 3.8 Å) in tens of seconds (iPhone GPU is
~2.5–3.5× slower than the M3 Pro's 15.5 s; cut timesteps to trade quality for speed).

## Notes / TODO
- Weights are bundled fp32 (672 MB). Shipping int8 (~190 MB) needs the Swift side to load a
  pre-quantized safetensors into `QW` and dispatch `quantizedMatmul` — a follow-up.
- The app generates the bundled **example** design (50-mer). Arbitrary design specs need the
  AtomWorks-subset featurizer in Swift (not yet ported).
- CLI validation without a device: `xcodebuild -scheme RFD3App -sdk iphoneos build CODE_SIGNING_ALLOWED=NO`.
