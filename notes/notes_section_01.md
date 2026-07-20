# Lab Notebook - Section 1

Created: 2026-07-20
Project: RFD3 → iPhone/iPad port (rfd3-ios)

---

## Entry 1 - [2026-07-20]

**Git State**: `8053523` | clean
**Working Directory**: `/Users/jcastellanos/repos/rfd3-ios`

### Summary

Ported the full RFdiffusion3 (RFD3) network — a 168M-parameter AlphaFold3-style all-atom
protein diffusion model (RosettaCommons `foundry/models/rfd3`) — to Apple MLX, as milestones
M0 + M1 of an iPhone/iPad deployment effort. Strategy mirrors the ProteinMPNN-iOS port:
build a PyTorch reference oracle, then reimplement every block in MLX and validate numerically
before writing any Swift.

- **M0** — ran RFD3 locally (M3 Pro, CPU fp32) on a 50-residue unconditional monomer and
  captured a gold fixture (`oracle/oracle_uncond50.npz`) with the post-AtomWorks features,
  the token-initializer outputs, every diffusion-block's inputs/outputs, and the per-step
  output.
- **M1** — exported the deployable weights to MLX safetensors (168,038,994 params; the 2.69 GB
  checkpoint is model + EMA shadow + Adam state) and reimplemented the entire network in MLX
  (`mlx_port/`, ~1,300 LOC: `rfd3_mlx.py`, `token_init.py`, `geom.py`, `sampler.py`), verified
  block-by-block against the oracle.

### Commands/Analysis

```bash
# M0: PyTorch reference oracle
python milestone0_oracle.py --name uncond50 --length 50 --timesteps 20 --n_recycle 2 --seed 0
# M1: weight export + MLX parity + generation
python export_weights.py                          # -> weights/rfd3_core.safetensors (672MB fp32)
cd mlx_port
python parity.py --block all                      # every block vs oracle (all pass)
python gen_demo.py --steps 200 --recycle 2 --device gpu   # end-to-end generation from noise
```

### Results

Full MLX↔PyTorch parity (MLX on CPU to isolate correctness; pass if max-abs ≤1e-4 OR
max-rel ≤1e-4). All blocks pass:

| component | rel err | note |
|---|--:|---|
| `token_initializer` (init_out) | ≤3e-7 | Q_L_init exact; embedders + rel-pos-enc + atom-pair + pairformer |
| `create_attention_indices` | **exact** | 0/700 rows differ (geometry) |
| `encoder` (sparse gather attn) | 1e-7 | |
| `diffusion_token_encoder` | 3e-7 | distogram + no-triangle pairformer |
| `diffusion_transformer` (18 blocks, 88% params) | 8e-6 | AdaLN + pair-bias attn + SwiGLU |
| `decoder` (cross-attn up/down-cast) | 6e-7 | atom↔token |
| `sequence_head` | 1e-7 | 100% index agreement |
| whole `diffusion_module` (per-step + 2× recycle + self-cond) | 8e-6 | |
| **full network** `feats → dm_out` | **6.9e-6** | coords; **seq indices 100%** |

End-to-end generation (`gen_demo.py`, 200 steps × 2 recycle, M3 Pro GPU):

| metric | value |
|---|---|
| wall-clock | 20.98 s (~105 ms/step) |
| atoms / finite | 700 / all finite |
| CA–CA adjacent distance | mean **3.82 Å** (range 3.76–3.88; physical ≈3.8) |
| sequence (50 aa) | `MGALTDMQVNSSGAVTTITSTYAVDGANQLTVTTTLEGDNTQVATSLSEN` |

![Generated CA backbone + CA-CA distance distribution](assets/1/generated_backbone.png)

Bugs caught by the parity harness during the port: RMSNorm eps convention (finfo-f32); a
hidden `force_bfloat16` cast in the reference pairformer (traced by matching an independent
fp64 computation — the MLX port was more accurate than the oracle; error 6.6e-3 → 8e-6 after
disabling it); and a dropped ReLU in `process_single_l/m` (P_LL rel 0.5 → 3e-7).

### Conclusion

RFdiffusion3's full 168M-parameter network was reimplemented in Apple MLX and verified against
the PyTorch reference to ~1e-6 relative error across every block — the complete feature→denoiser
path matches at rel 6.9e-6 with 100% sequence-index agreement, and `create_attention_indices`
matches exactly. The assembled EDM sampler generates physically valid de novo backbones from
noise (CA–CA adjacent spacing 3.82 Å, realistic sequence). This clears the numerically-hard,
highest-risk part of an iPhone/iPad port: RFD3 now runs as a standalone MLX generator. On an
M3 Pro, 200 sampling steps take ~21 s for a 50-residue design, consistent with the feasibility
estimate. Remaining work is productionization — int8/int4 quantization + a step-count/recycle
latency sweep (M2), then transcription to mlx-swift with a Swift AtomWorks-subset featurizer for
on-device deployment (M3).

Backbone bond geometry of the generated structure (all within ideal ranges — a chemically
valid backbone, not just plausible CA spacing): N–CA 1.46 Å, CA–C 1.52 Å, C=O 1.24 Å,
C–N peptide 1.31 Å (sd ≤0.03).

### Details

- [Generated structure (PDB, 250 atoms N/CA/C/O/CB × 50 res)](assets/1/generated_structure.pdb)
- [Full parity table](assets/1/parity_results.txt)
- [Detailed log: environment, commands, findings, caveats](assets/1/details.md)
- Feasibility background: [`../RFD3-iOS-feasibility.md`](../RFD3-iOS-feasibility.md);
  plan/status: [`../PLAN.md`](../PLAN.md)

---

## Entry 2 - [2026-07-20]

**Git State**: `0d617d8` | clean
**Working Directory**: `/Users/jcastellanos/repos/rfd3-ios`

### Summary

Benchmarked RFD3 diffusion runtime: the ported **MLX** implementation vs the **PyTorch-MPS**
reference, on the same Apple M3 Pro. Motivated by the question "how does MLX compare to MPS?"
Both timed on the identical problem (50-res unconditional monomer, 200 timesteps × n_recycle=2,
batch 1, fp32), warmup + device-synced reps. An initial end-to-end comparison was red-teamed
for fairness (it found the MPS timed region included per-step host syncs and post-processing my
MLX path skipped, and that the MLX end-to-end number was inflated by a numpy index round-trip);
this entry reports the corrected, apples-to-apples measurement.

### Commands/Analysis

```bash
python bench_runtime.py    --device mps --timesteps 200 --recycle 2 --reps 3   # torch MPS, full rollout
python bench_fair_torch.py --device mps --steps 200 --recycle 2                # torch MPS, nn-only (cached idx)
cd mlx_port
python bench_mlx.py --device gpu --mode full    --steps 200 --recycle 2 --reps 3
python bench_mlx.py --device gpu --mode nn_only --steps 200 --recycle 2 --reps 3
```

### Results

| config | per design | per step | vs MPS |
|---|--:|--:|--:|
| PyTorch MPS — full sampler rollout | 29.98 s | 150 ms | 1.00× |
| PyTorch MPS — nn-only (cached indices) | 29.04 s | 145 ms | 1.03× |
| MLX GPU — full (numpy index regen) | 22.74 s | 114 ms | 1.32× |
| **MLX GPU — nn-only (cached indices)** | **15.90 s** | **80 ms** | **1.83×** |

**Fair backend comparison** (identical work — 200 denoiser forwards, n_recycle=2, attention
indices cached on both, fp32, no sampler/host overhead): **MLX 15.90 s vs MPS 29.04 s → MLX
~1.83× faster on the same GPU.** MPS full-vs-nn-only differ by only ~0.9 s, so MPS's time is
genuinely the denoiser forward (not host/sampler artifacts). MLX's `full` carries ~6.8 s of
numpy `create_attention_indices` host round-trip — an implementation artifact, not a backend
cost; a native-MLX index kernel would put MLX end-to-end near ~17 s. Precision parity verified
(both fp32; no MPS CPU op-fallback, checked with `PYTORCH_ENABLE_MPS_FALLBACK=1`); CFG off
(1 network eval/step).

### Conclusion

On the M3 Pro, MLX runs RFD3's denoiser ~1.8× faster than the PyTorch-MPS reference on an
apples-to-apples basis (15.9 vs 29.0 s for 200 steps × 2 recycle, indices cached both sides,
fp32). Since PyTorch-MPS is macOS-only with no iOS backend, MPS was never an on-device option —
MLX is the deployment runtime for iPhone/iPad and carries no speed penalty vs the reference on
Mac (if anything, faster). MLX's end-to-end path currently spends ~6.8 s on a numpy
attention-index round-trip that a native-MLX/Swift index kernel removes. These are Mac fp32
numbers; on-device iPhone runtime at fp16/int8 remains to be measured.

### Details

- [Benchmark results + fairness notes](assets/2/benchmark_results.txt)
- Harnesses: `bench_runtime.py`, `bench_fair_torch.py`, `mlx_port/bench_mlx.py`

---
