# RFD3 → iPhone/iPad — implementation plan

Goal: run **RFdiffusion3 (336M-param all-atom diffusion)** on-device (iPad first, then
iPhone) via **MLX-Swift**, int8-quantized. Strategy mirrors the validated
`../proteinmpnn-ios` port: **prove parity in Python before writing Swift.**

Background & rationale: `../RFD3-iOS-feasibility.md`.

## Why this is tractable
- Triangle attention/multiplication are **OFF** in RFD3's production config (the expensive
  AF3 ops are absent).
- **No pLM/MSA** dependency — the whole model is 336M params (int8 ≈ 390 MB).
- Latency is the constraint but **tunable**: `num_timesteps` (200) and `n_recycle` (2) are
  inference-time knobs; runtime is linear in steps.
- We already own the MLX + iOS toolchain (SimpleFold bench, MPNN port).

## Milestones

### M0 — Reference oracle (PyTorch)  ← in progress
Run RFD3 on a small design and capture golden fixtures:
- Post-AtomWorks feature dict `f` (the model input), the sampled noise + RNG seed.
- Per-block intermediate tensors (token initializer out, encoder out, per-recycle
  `S_I/Z_II`, transformer out, decoder out, `X_out`, `sequence_logits`).
- Final coordinates + sequence for a deterministic seed.
Output: `oracle/oracle_<name>.npz` + a JSON manifest of shapes/dtypes.
Gate: RFD3 runs end-to-end locally; fixtures reproducible across runs at fixed seed.

### M1 — Python-MLX parity (blocked by M0)
- Weight conversion: strip optimizer state (2.69 GB → 1.34 GB), map ~1616 PyTorch tensor
  names/layouts → MLX, save safetensors.
- Reimplement the forward in MLX: token initializer, atom encoder/decoder (local gather
  attention), diffusion token encoder, 18-block diffusion transformer, decoder, sequence
  head; EDM sampler + recycle loops on host.
- Validate: single denoiser step per-block ≤ ~1e-4 vs oracle; then full rollout structure
  match (allowing RNG-path differences — use captured noise to make it deterministic).

### M2 — Quant + latency/quality sweep (blocked by M1)
- `nn.quantize` int8/int4 weight-only, group_size 64. **Keep fp32:** geometry/index math
  (`create_attention_indices`), distogram bucketize, self-conditioning, featurization, EDM
  output projection, timestep/adaLN MLPs, sequence head.
- Sweep `num_timesteps` ∈ {20,50,100,200} × `n_recycle` ∈ {1,2}; log wall-clock, RMSD drift
  vs fp32 rollout, and a designability proxy (self-consistency after MPNN+fold, batched).

### M3 — mlx-swift + on-device (blocked by M1)
- Transcribe validated MLX Python → mlx-swift (shared API).
- Port AtomWorks-subset featurizer to Swift (standard residues first; tiny CCD subset).
- iOS app target, **Increased Memory Limit** entitlement, weights as on-demand resource.
- Run on **iPad** (M-series; anchor transfers directly), then **iPhone**.
- Gate: a valid backbone + sequence generated on device; wall-clock recorded.

## Decisions
- Oracle runs **locally on M3 Pro** (best for instrumenting intermediates); A100 cluster
  (`red-a100*` in ssh config) is fallback if local install/inference fails.
- Isolated in `rfd3-ios/` with its own `uv` venv (like `proteinmpnn-ios/`).
- First on-device target: **iPad**, then iPhone.
- Drop H-bond conditioning (needs external HBPLUS C program).
- First design task: small **unconditional monomer** (simplest input path), then a small
  binder once the pipeline is proven.

## Status log

### ✅ M0 complete
- `rc-foundry[rfd3]` installed into `.venv`; checkpoint `checkpoints/rfd3_latest.ckpt` (2.69 GB).
- RFD3 runs locally (CPU fp32). 50-res unconditional monomer, 20 steps, 5.6 s.
- Oracle fixture `oracle/oracle_uncond50.npz` (108 MB) + manifest: captures `feats`, `X_noisy_L`,
  `t`, token-initializer outputs, and **every diffusion-module block's inputs AND outputs**
  (encoder / diffusion_token_encoder / diffusion_transformer / decoder / sequence_head), the
  single-step `dm_out`, and the full rollout structure. Every block is now independently
  portable + verifiable.
- **Finding: deployable model is 168 M params, not 336 M** (checkpoint = model + EMA shadow +
  Adam). Feasibility doc corrected (int8 ≈ 195 MB).
- **✅ RESOLVED (2026-07-28) — the port now exports the EMA `shadow.*` weights.** The old flag
  ("confirm whether official `rfd3 design` matches `model` or `shadow`") is settled: **inference
  runs the shadow.** `foundry/training/EMA.py:62-67` dispatches per call on `self.training`
  (`if self.training: model(...) else: shadow(...)`), with no Lightning callback involved;
  `foundry/inference_engines/base.py:196` calls `.eval()` and nothing on the inference path calls
  `.train()`. `rfd3/engine.py:279` → `trainer.validation_step` → `rfd3/trainer/rfd3.py:220`
  `model.forward(...)` IS the EMA wrapper, which is why the trainer comment at rfd3.py:219 applies
  to inference. Verified causally, not just by reading: perturbing a weight in `ema.model` leaves
  the wrapper's output bit-identical; the same perturbation in `ema.shadow` changes it.
  **Root cause of the wrong export:** `export_weights.py` and `milestone0_oracle.py` both searched
  `["module","model","ema_model","shadow",...]` for the first attribute owning `diffusion_module`.
  On a Fabric-wrapped EMA that resolves to `EMA.model` — the raw net — and breaks before `shadow`.
  800 of 807 tensors were from the wrong set (median 4.5%, max 57.5% relative difference).
  **Fix:** branch selection moved to `rfd3_weight_set.py` (by name, not attribute order; 12 unit
  tests), shared by both scripts so they cannot drift; the exporter now verifies all 807 tensors
  against the checkpoint namespace and aborts on any mismatch; `weight_set`/`which` is stamped into
  the safetensors metadata, the oracle manifests, the `.rfd3pack` manifest (**format 2**, provenance
  required, derived from the safetensors header — never a human flag) and the RFD3Kit golden.
  All fixtures were regenerated on shadow weights and **`rfd3-parity` returned to ALL PASS**
  (`binder.dm.X_L` rel 1.04e-5 vs 1.34e-5 before) — the port is weight-agnostic and correct.
  NOTE: this is a **fidelity** fix, not a measured quality improvement; designability was not
  benchmarked. Every latency/quality number recorded before this date describes the raw-weight
  model — see the int8 sweep caveat below.

### 🔟 M1 in progress
- `export_weights.py` → `weights/rfd3_core.safetensors` (672 MB fp32, 807 tensors) — standalone,
  no foundry dependency.
- MLX scaffold: `mlx_port/rfd3_mlx.py` (layers) + `mlx_port/parity.py` (harness; runs MLX on CPU
  to isolate correctness, abs OR rel ≤ 1e-4).
All verified against the CPU-fp32 oracle (`mlx_port/parity.py`, run MLX on CPU):

| block | rel err | notes |
|---|--:|---|
| `sequence_head` | 1e-7 | + 100% index agreement |
| `encoder` (LocalAtomTransformer, sparse gather attn) | 1e-7 | `full=False` path |
| `diffusion_token_encoder` (distogram + no-triangle pairformer) | 3e-7 | S_I 3e-9, Z_II 3e-7 |
| `diffusion_transformer` (18 blocks, 88% of params) | 8e-6 | AdaLN + pair-bias full attn + SwiGLU |
| `decoder` (GatedCrossAttention up/down-cast) | 6e-7 | atom↔token, grouping = reshape (atom14) |
| **`diffusion_module` (WHOLE per-step fwd + 2× recycle + self-cond)** | **8e-6** | coords 8e-6, **seq indices 100%** |

**The entire per-step forward network (the 400×/design hot path) is ported to MLX and verified
end-to-end.** Key gotchas resolved: RMSNorm eps = finfo(f32); the oracle's pairformer has a
hardcoded `force_bfloat16` cast (disabled at class-init in the oracle for a clean fp32 gold, so
MLX fp32 matches — bf16 becomes a deployment precision choice); atom14 → uniform 14-atom/token
grouping makes ungroup/group a reshape; distogram self-cond uses sigma_data=1 (vs 16 internally).

### ✅ M1 COMPLETE — full standalone MLX generator, verified end-to-end
- `token_initializer` (`token_init.py`): OneDFeatureEmbedder, RelativePositionEncoding×2,
  SinusoidalDistEmbed, PositionPairDistEmbedder, atom-pair P_LL, no-triangle pairformer, pooling.
  Verified vs captured `init_out`: Q_L_init exact, C_L/S_I/P_LL/Z_II rel ≤3e-7.
- `create_attention_indices` (`geom.py`): build_index_mask + kNN topk. **Exact** match vs captured
  atom indices (0/700 rows differ).
- **Full network (`feats → token_initializer → diffusion_module → dm_out`): coords rel 6.9e-6,
  seq indices 100%.** Every learned weight+op verified.
- EDM sampler (`sampler.py`) + generation demo (`gen_demo.py`): **generates a valid de novo
  backbone from noise** — 200 steps on M3 Pro GPU in ~21 s, CA–CA adjacent dist mean **3.82 Å**
  (physical ~3.8), finite, realistic sequence. (MLX RNG ⇒ independent sample, not a bit-match of
  the oracle's stochastic trajectory; the deterministic parts — schedule/denoiser/indices — are
  all verified.)

Run: `cd mlx_port && python parity.py --block all` (all pass) ; `python gen_demo.py --steps 200`.

Caveats / follow-ups: token-attention assumed full (correct for L ≤ token n_keys; wire real
n_keys for large proteins); per-step index regen currently round-trips to numpy (optimize to
pure-MLX); conditional modes (binder/motif) reuse the same verified net but their AtomWorks
featurization is a separate port (part of M3).

### ✅ M2 COMPLETE — quantization + latency/quality sweep
Weight-only PTQ (MLX `mx.quantize`, group_size 64) via `linear()` dispatch; harness
`mlx_port/bench_quant.py`. Full results: `notes/assets/3/quant_summary.md`.
- **Sizes (168M):** fp32 672 MB → **int8 190 MB (3.5×, 1.13 B/param)** → int4 106 MB (6.4×).
- **int8 = recommended default:** per-step fidelity 0.12 Å vs fp32, tracks fp32 within ~0.44 Å
  at 200×2, all structures valid; latency ≈ fp32 (a *memory* win at 50-mer, not speed).
- **int4 not worth it for RFD3:** full int4 drifts ~5 Å (coordinate-critical layers can't take
  4-bit; errors compound over ~400 evals); int4-mixed (protect sensitive layers) is *bigger*
  than int8 (216 MB). SimpleFold's "int4 costs a little" does NOT transfer — RFD3 regresses
  coords each step.
- **Latency levers:** num_timesteps ~linear (20×2=2.2 s … 200×2=21.7 s on M3 Pro); n_recycle=1
  saves ~20% but hurts int8 stability (recycle=2 keeps int8 drift <0.5 Å; recycle=1 can jump to
  a different valid basin). iPhone (~2.5–3.5× slower): int8 200×2 ≈ 50–70 s, 20×2 ≈ 5–7 s.
- Caveat: RMSD-vs-fp32 is a proxy (confounded by sampler chaos); true designability
  (MPNN+fold self-consistency) is a downstream eval, not measured.

#### ✅ int8 sweep RE-RUN on shadow weights (resolves the weight-set caveat above)
The M2 numbers were on the raw-`model` net. Re-verified on the correct EMA `shadow` weights:
- **Per-step fidelity (full HSA 638 tok):** int8 vs fp32 coord RMSD **0.06–0.09 Å**, sequence
  agreement **97.5–100%** across the schedule (harness `mlx_port/bench_int8_fidelity.py`).
  int8 fidelity HELD — actually tighter than the raw-weight 0.12 Å (different system: full HSA
  vs 50-mer). **The "int8 ≈ lossless" conclusion survives the weight-set correction.**
- **End-to-end (9 designs, 200×2, 60-res binder):** 97.6% valid, **9/9 docked**, drift 0.000,
  interface 3.18 ± 0.84 Å. Quality preserved. Data: `bench/albumin_full_binders_int8/`.
- **New finding — int8 latency is bimodal on full HSA:** median **389 s/design**, but 2/9 spiked
  to 2030 s and 6979 s (transient atom-pair peak → severe GPU-memory pressure). The 50-mer
  "latency ≈ fp32" does not capture this tail; on large systems int8 latency is high-variance.

## M3 — mlx-swift + on-device  (🔟 in progress)
Swift package in `swift/` (mlx-swift 0.31.6). Golden-vector parity harness `rfd3-parity`
validates each transcribed block against fixtures exported from the oracle
(`mlx_port/export_swift_fixture.py`).
- ✅ Toolchain: `swift build` clean on Mac; metallib workaround for the CLI documented
  (`swift/README.md`); Xcode bundles it automatically for the app.
- ✅ **Full network transcribed + verified in Swift** (`swift/Sources/RFD3Core/`, ~790 LOC):
  Ops, SequenceHead, DiffusionTransformer, encoder, DiffusionTokenEncoder, Decoder,
  DiffusionModule (per-step + recycle), TokenInitializer, create_attention_indices — every block
  matches the oracle at the same rel error as Python (full network feats→dm_out coords 6.9e-6,
  seq 100%; attn indices 100% elementwise).
- ✅ **Standalone Swift generator (`rfd3-gen`)**: feats → TokenInitializer → EDM sampler →
  valid PDB, entirely in mlx-swift. **Bit-identical to the Python generator** (same seq +
  CA-CA geometry at seed 0) and faster (200 steps 15.5 s vs 22.7 s — native-GPU indices).
- ⬜ **AtomWorks-subset featurizer in Swift** (the hard non-NN part: build `feats` from a design
  spec — tokenization, reference conformers/atom14 layout, index tensors). Biggest remaining risk.
- ✅ **iOS app scaffolded + build-validated** (`swift/project.yml` XcodeGen, `swift/App/`):
  `RFD3App` SwiftUI generate UI over `RFD3Core`, increased-memory-limit entitlement wired,
  iPhone+iPad / iOS 17+. `xcodebuild -sdk iphoneos … -skipPackagePluginValidation` (mlx-swift
  ships a CudaBuild plugin that trips non-interactive validation) → **BUILD SUCCEEDED**; Xcode
  builds + bundles the Metal lib automatically (`RFD3App.app/mlx-swift_Cmlx.bundle/default.metallib`).
- ⬜ **Run on device**: copy `rfd3_core.safetensors` into `swift/Resources/`, set signing team +
  provision the Increased-Memory-Limit capability on the App ID, deploy to the connected iPad/
  iPhone, tap Generate; measure on-device runtime + peak memory. (Devices are already connected.)
- ⬜ Ship **int8** weights (~190 MB): export a pre-quantized safetensors and add Swift-side `QW`
  loading + `quantizedMatmul` dispatch (Python side already proven).
- ⬜ AtomWorks-subset featurizer in Swift (for arbitrary design specs; app currently uses the
  bundled example feats).
- Optional: designability eval (LigandMPNN — already ported — + a fold check) to validate int8 on
  the metric that matters; native-MLX `create_attention_indices` to cut the ~6.8 s/design host
  round-trip.
