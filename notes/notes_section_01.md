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

## Entry 3 - [2026-07-20]

**Git State**: `0044691` | clean
**Working Directory**: `/Users/jcastellanos/repos/rfd3-ios`

### Summary

M2 — quantization + latency/quality sweep for the MLX RFD3 port. Added weight-only PTQ
(MLX `mx.quantize`, group_size 64) routed through a `linear()` dispatch (fp32 array vs a `QW`
quantized-weight object), and swept precision × num_timesteps × n_recycle on the M3 Pro GPU.
Quality measured as RMSD vs the fp32 result at the **same sampler seed** (identical noise ⇒
weights are the only variable). Harness: `mlx_port/bench_quant.py`.

### Commands/Analysis

```bash
cd mlx_port
python bench_quant.py --steps 20 50 100 200 --recycle 1 2   # sizes + fidelity + full sweep
```

### Results

Weight sizes (168 M params): fp32 **672 MB** → **int8 190 MB (3.5×, 1.13 B/param)** →
int4 106 MB (6.4×) → int4-mixed 216 MB.

Per-step fidelity vs fp32 (deterministic): int8 **0.12 Å** / 92% seq; int4 1.33 Å / 16%;
int4-mixed 0.82 Å / 50%.

Latency (per design, s): int8 ≈ fp32 (±10%) — a memory win, not speed, at 50-mer.
num_timesteps ~linear (20×2 = 2.2 s … 200×2 = 21.7 s); n_recycle=1 saves ~20%.

int8 rollout drift vs fp32 (same seed): recycle 2 stays **<0.5 Å** at all step counts;
recycle 1 can jump to a different — still valid (CA-CA ~3.8 Å) — basin (3.6 Å @ 50 steps).

![Quantization frontier](assets/3/quant_frontier.png)

### Conclusion

**int8 weight-only quantization is the deployment recommendation for RFD3**: 190 MB (3.5×
smaller, trivially fits an 8 GB iPhone), per-step error 0.12 Å, tracks fp32 within ~0.44 Å at
the production 200×2 setting with all structures valid, and latency-neutral. **int4 does not
pay off for RFD3** — full int4 drifts ~5 Å (its coordinate-critical adaLN/output/`to_r_update`/
sequence-head layers cannot tolerate 4-bit and error compounds over ~400 sequential denoiser
evals), and protecting those layers (int4-mixed) makes the model *larger* than int8. This
contradicts the SimpleFold "int4 costs a little" result: RFD3 regresses coordinates every step,
so it is materially more int4-sensitive. Use n_recycle=2 (it stabilizes int8). Caveat:
RMSD-vs-fp32 is a proxy confounded by sampler chaos; the real metric — designability via
MPNN + fold self-consistency — remains to be measured (a natural M3 add-on with the already-
ported LigandMPNN).

### Details

- [Full quantization summary](assets/3/quant_summary.md)
- [Raw sweep log](assets/3/quant_sweep_raw.txt)
- Harness: `mlx_port/bench_quant.py`; quant added in `mlx_port/rfd3_mlx.py` (`QW`,
  `quantize_weights`, `SENSITIVE`)

---

## Entry 4 - [2026-07-21]

**Git State**: `086105b` | clean (branch `rfd3-binder-ondevice`)
**Working Directory**: `/Users/jcastellanos/repos/rfd3-ios`

### Summary

De-novo protein **binder design on-device (M4)** and a full-length-albumin benchmark. Ported the
RFD3 input featurizer to both Swift (`Featurizer/PDBParse/Ragged.swift`, so the iPhone app can
featurize an arbitrary protein target + binder with no Python) and Python (`mlx_port/featurizer.py`),
the latter **verified bit-exact against the real AtomWorks pipeline** (IIA fixture: coord max|Δ|
2.8e-5, all ~45 feats match). Added binder-design app UI (target picker, PDB-code field, progress
bar + ETA) and `rfd3-bench`/`rfd3-featurize` CLIs. Then benchmarked de-novo binders against the
**whole HSA structure** (1AO6 chain A, 578 res) at Sudlow site I on the MLX Metal port.

### Commands/Analysis

```bash
# featurizer parity (Python vs AtomWorks oracle) — all feats match, coord Δ 2.8e-5
python -c "from featurizer import parse_pdb, featurize_binder; ..."   # see details.md
# full-HSA benchmark (MLX Metal GPU; resumable, per-seed checkpoints)
cd mlx_port && python bench_full_binder.py 10 200 60     # 200 steps x 2 recycle, 60-res binder
# -> bench/albumin_full_binders/{binder_seedNN.pdb, seedNN.json, stats.csv}
```

Root-caused (by bisection: IIA explodes too → not scale; bundled known-good feats explode too →
not featurizer → sampler) a **motif-path bug in the Python `DiffusionModule`**: the fixed-atom mask
used bitwise `~m` on an int32 array (`0→-1, 1→-2`) instead of `1 - m`, poisoning `t_L`/`t_I` and
detonating the fixed target (~150 Å drift). The on-device Swift path used `1 - m` and was never
affected. Fix landed; re-verified.

### Results

Full HSA = **638 tokens / 5439 atoms**. Ran 7 designs (stopped early — enough data).

| metric | mean ± std | min | max |
|---|---|---|---|
| time / design | 1058 ± 160 s (~17.6 min) | 821 | 1321 |
| ms / step | 5288 | | |
| backbone valid | 98.3 % | — | — |
| binder CA–CA (Å) | 3.84 ± 0.02 | 3.81 | 3.87 |
| binder Rg (Å) | 11.8 ± 1.0 | 10.1 | 12.9 |
| interface min (Å) | 3.14 ± 0.97 | 1.34 | 4.54 |
| contacts < 8 Å | 131 ± 54 | 40 | 216 |
| contacts < 5 Å | 12.7 ± 8.9 | 4 | 28 |
| binder → hotspot (Å) | 7.4 ± 2.6 | 3.3 | 9.9 |
| **target drift (Å)** | **0.00 ± 0.00** | 0.00 | 0.00 |

Docked (iface ≤5 Å & ≥50 contacts <8 Å): **6/7**. Best = seed 1 (216 contacts, 1.34 Å, on-hotspot).
RAM ~2.8 GB, dominated by the dense atom-pair `P_LL[5439²×16]` = 1.9 GB.

### Conclusion

On-device de-novo binder design works end-to-end, and the MLX port scales to a whole 578-residue
target. The RFD3 featurizer was reproduced (Swift + Python, the Python one verified bit-exact vs
AtomWorks), enabling arbitrary protein targets without the Python/PyTorch stack. A latent bug in the
Python motif path — a bitwise `~m` on an int32 fixed-atom mask (→ −1/−2 instead of 1/0) that
poisoned the per-atom noise schedule and blew the fixed target apart (~150 Å drift) — was
root-caused by bisection and fixed to match the already-correct Swift path (`1 − m`); the on-device
app was never affected. Benchmarking 7 de-novo binders against full HSA (MLX Metal, 200 steps × 2
recycle) gave uniformly valid backbones (98 % CA–CA, Rg ~10–13 Å), a perfectly held target (drift
0.000 Å on all 7 — the fix, confirmed at scale), and 6/7 docked at Sudlow site I (seed 1 best at 216
contacts / 1.34 Å / on-hotspot). Cost: ~17.6 min and ~2.8 GB per design, the RAM dominated by the
1.9 GB dense atom-pair — which is why whole-protein targets run on the Mac but need the
chunked/local atom-pair port to ever fit on-device. These are geometric/interface metrics, **not
designability-validated binders** — MPNN redesign + refold self-consistency is the outstanding next step.

### Details

- [Full reproduction + per-design table + designed sequences](assets/4/details.md)
- [Benchmark stats (7 designs)](assets/4/stats.csv)
- [Best design — seed 1 (target chain A + binder chain B)](assets/4/binder_seed01_best.pdb)
- Featurizer: `mlx_port/featurizer.py`, `swift/Sources/RFD3Core/Featurizer.swift`; harness:
  `mlx_port/bench_full_binder.py`; fix in `mlx_port/rfd3_mlx.py` (`1 - m`, not `~m`)

---

## Entry 5 - [2026-07-22]

**Git State**: `b435452` | clean (branch `rfd3-binder-ondevice`)
**Working Directory**: `/Users/jcastellanos/repos/rfd3-ios`

### Summary

Speed-optimization campaign for full-HSA binder sampling (the M4 benchmark, 638 tokens /
5439 atoms). Started from the question "can we run trajectories in parallel to use the spare
RAM?" and profiled first — which redirected the whole effort. Landed **3.2× faster per design
with quality statistically unchanged**, driven mostly by memory hygiene, not parallelism.

### Commands/Analysis

Per-step profiling (D=1 full HSA) showed the step was ~50% CPU (NumPy neighbour-index build:
a 5439-wide distance matrix + full argsort, every step) and ~50% GPU network. Investigated
each lever with isolated experiments (`mlx_port/bench_full_binder.py [N] [steps] [blen] [batch]
[prec]`, and ad-hoc probes):

```bash
# final config (bf16 + 4GB cache cap + argpartition + GPU index, D=1):
python bench_full_binder.py 10 200 60 1 bf16   # -> bench/albumin_full_binders_bf16/
```

### Results

Isolated findings (full HSA, D=1):
- **MLX buffer-cache cap ~2.3×** (6.95→2.95 s/step). Peak unchanged (~27 GB transient); without
  a cap MLX hoards freed buffers to that peak and the resident bloat causes per-step allocation
  churn. Biggest single win — and a reversal of my initial wrong call that the cap "thrashed".
- **argpartition top-k** replacing the full argsort — **byte-identical** indices, atom-index
  1831→968 ms. Ported to Swift too (on-device).
- **GPU-ified index build** (`create_attention_indices_mlx`, translated from Swift) — **100.000%
  identical** indices, index build 1563→368 ms (~4×), moved off CPU.
- **bf16 compute** −14%, quality intact; **int8** −7% and 3.5× smaller weights (on-device pick).
- **Batching D>1**: helps small targets but is *slower* for full HSA (transient peak dominates,
  D=8 → 41 GB > RAM). Kept for small targets; default D=1.

End-to-end, 10 designs each:

| | original | optimized |
|---|---|---|
| config | fp32, argsort, no cache | bf16 + 4 GB cache + argpartition + GPU index |
| time/design | 1058 ± 160 s | **334 ± 9 s** (**3.2×**) |
| ms/step | 5288 | 1668 |
| CA-CA valid | 98% | 97 ± 2% |
| interface min | 3.14 Å | 3.28 ± 0.90 Å |
| contacts <8 Å | 131 | 131 ± 49 |
| binder→hotspot | 7.4 Å | 6.7 ± 2.6 Å |
| target drift | 0.000 | 0.000 |

### Conclusion

Full-HSA sampling was **allocation-bound, not compute-bound** — the headline lesson. The
parallelism question pointed at the right area (per-step overhead) but the payoff was memory
hygiene, not batching or precision: a one-line **buffer-cache cap gave ~2.3×**, and stacking
argpartition (~1.25×), a GPU-resident index build (~1.4×), and bf16 (~1.14×) compounded to
**3.2× (1058→334 s/design)** with **variance collapsed** (±160→±9 s) and quality statistically
identical (validity, contacts, drift all unchanged; drift exactly 0.000). Batching, the original
hypothesis, was *counterproductive* for full HSA (transient-peak-bound) and is retained only for
small targets. The remaining structural lever is the chunked/local atom-pair (collapse the 27 GB
transient) — it would unlock batching for full HSA and whole-protein targets on-device.

### Details

- [Optimized 10-design stats](../bench/albumin_full_binders_bf16/stats.csv) (git-tracked)
- Commits (branch `rfd3-binder-ondevice`): `cd64f75` argpartition · `86abd8a` argPartition (Swift)
  · `0c1929e` batched D>1 · `87dc061` bf16 · `91a5db3` cache cap · `1bd0e99` GPU index · `b435452`
  optimized benchmark data
- New: `create_attention_indices_mlx` + `to_bf16` in `mlx_port/{geom,rfd3_mlx}.py`

---
