# RFD3 in MLX-Swift (M3)

Transcription of the validated Python MLX port (`../mlx_port`) to [mlx-swift](https://github.com/ml-explore/mlx-swift)
(0.31.6), toward on-device iPad/iPhone. Each block is parity-checked against golden vectors
exported from the PyTorch oracle.

## Status
| block | Swift | parity vs oracle |
|---|---|---|
| foundational ops (linear, rmsNorm, silu) | ✅ `Ops.swift` | — |
| `SequenceHead` | ✅ | logits rel 1.45e-7, indices 100% |
| `DiffusionTransformer` (18 blocks, 88% of params) | ✅ `DiffusionTransformer.swift` | rel 8.27e-6 |
| encoder / dtok / decoder / token_init / sampler | ⬜ TODO (mechanical, same API) | |
| AtomWorks-subset featurizer (Swift) | ⬜ TODO | |
| iOS app (Xcode + Increased Memory Limit) | ⬜ TODO | |

Swift parity matches the Python MLX port to the same relative error — the transcription is
mechanical and faithful.

## Build & run parity (macOS)
```bash
# 1. export the golden fixture (from repo root, in the python venv):
#    python mlx_port/export_swift_fixture.py   -> ../weights/swift_fixture.safetensors
swift build -c release

# metallib note: plain `swift build` does NOT compile mlx-swift's Metal shader lib
# (Xcode does, via its Metal compile step). For the CLI, colocate a version-matched
# (mlx-swift 0.31.6) default.metallib next to the binary as `mlx.metallib`:
cp <an mlx-swift 0.31.6 Xcode build>/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib \
   .build/release/mlx.metallib

./.build/release/rfd3-parity ../weights   # loads rfd3_core.safetensors + swift_fixture.safetensors
```
For the iOS app target, Xcode builds and bundles the metallib automatically — no workaround needed.

## Layout
- `Sources/RFD3Core/` — the MLX-Swift model (grows block-by-block from `../mlx_port/*.py`).
- `Sources/rfd3-parity/` — CLI golden-vector parity harness (runs on Mac; same Metal backend).
