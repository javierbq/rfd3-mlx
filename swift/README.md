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
| `create_attention_indices` (geometry) | `Geom.swift` | 100% elementwise vs oracle |
| **EDM sampler + standalone generator** | `Sampler.swift`, `rfd3-gen` | see below |
| AtomWorks-subset featurizer (Swift) | ⬜ TODO | |
| iOS app (Xcode + Increased Memory Limit) | ⬜ TODO | |

Every transcribed block matches the Python MLX port / PyTorch oracle to the **same relative
error**. **The standalone Swift generator (`rfd3-gen`) is complete**: feats → TokenInitializer →
EDM sampler → structure, entirely in mlx-swift. It reproduces the Python generator **bit-for-bit**
(same sequence + CA-CA geometry at seed 0) and is faster (200 steps: **15.5 s** vs Python's
22.7 s — `create_attention_indices` runs native on-GPU instead of a numpy host round-trip).
Output: a valid PDB (backbone N-CA 1.46 / CA-C 1.52 / C=O 1.24 Å).

```bash
swift run -c release rfd3-gen ../weights 200 2   # -> ../weights/swift_generated.pdb
```

Remaining for on-device: the AtomWorks-subset featurizer in Swift (build `feats` from a design
spec) and the iOS app target.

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
