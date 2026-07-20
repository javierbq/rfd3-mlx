# RFD3 in MLX-Swift (M3)

Transcription of the validated Python MLX port (`../mlx_port`) to [mlx-swift](https://github.com/ml-explore/mlx-swift)
(0.31.6), toward on-device iPad/iPhone. Each block is parity-checked against golden vectors
exported from the PyTorch oracle.

## Status — all learned blocks transcribed + verified (Swift vs PyTorch oracle)
| block | file | parity vs oracle |
|---|---|---|
| foundational ops (linear, rmsNorm, silu, relu, Transition) | `Ops.swift` | — |
| `SequenceHead` | `SequenceHead.swift` | logits rel 1.45e-7, indices 100% |
| `DiffusionTransformer` (18 blocks, 88% params) | `DiffusionTransformer.swift` | rel 8.27e-6 |
| `LocalAtomTransformer` (encoder, sparse attn) | `DiffusionTransformer.swift` | rel 1.43e-7 |
| `DiffusionTokenEncoder` (distogram + pairformer) | `TokenEncoder.swift` | S 3.4e-9, Z 3e-7 |
| `Decoder` (GatedCrossAttention up/down-cast) | `Decoder.swift` | A 6.4e-7, Q 2e-7 |
| **`DiffusionModule`** (per-step + 2× recycle + self-cond) | `DiffusionModule.swift` | coords 6.9e-6, seq 100% |
| `TokenInitializer` (embedders, rel-pos, pooling) | `TokenInit.swift` | init_out ≤3e-7 |
| **full network** feats → dm_out | (composition) | coords 6.9e-6, seq 100% |
| `create_attention_indices` (geometry) | ⬜ TODO | |
| EDM sampler loop | ⬜ TODO | |
| AtomWorks-subset featurizer (Swift) | ⬜ TODO | |
| iOS app (Xcode + Increased Memory Limit) | ⬜ TODO | |

Every transcribed block matches the Python MLX port / PyTorch oracle to the **same relative
error** — the transcription is mechanical and faithful. The complete learned model runs in
Swift from raw features to the per-step denoiser output. Remaining: the geometry
(`create_attention_indices`), the EDM sampler host loop (both mechanical), then the featurizer
and the iOS app.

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
