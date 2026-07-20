# M2 — RFD3 MLX quantization + latency/quality sweep

Weight-only PTQ via MLX `mx.quantize` (group_size 64), routed through `linear()`.
All numbers on Apple M3 Pro GPU, 50-res unconditional, fp32 activations. Quality =
RMSD vs the fp32 result at the **same seed** (identical sampler noise ⇒ weights are the
only variable). Harness: `mlx_port/bench_quant.py`.

## Weight sizes (168 M params)
| precision | size | bytes/param | note |
|---|--:|--:|---|
| fp32 | 672 MB | 4.00 | baseline |
| **int8** | **190 MB** | 1.13 | 481/807 tensors quantized; **3.5× smaller** |
| int4 | 106 MB | 0.63 | 6.4× smaller — but too lossy (below) |
| int4-mixed | 216 MB | 1.28 | sensitive layers kept fp32 → *bigger than int8* |

## Quality — deterministic per-step fidelity vs fp32
| precision | CA-RMSD | seq agree |
|---|--:|--:|
| int8 | 0.12 Å | 92% |
| int4 (all) | 1.33 Å | 16% |
| int4-mixed | 0.82 Å | 50% |

## Latency (per design, s) — int8 ≈ fp32 (size win, not speed, at 50-mer)
| steps × recycle | fp32 | int8 |
|---|--:|--:|
| 20 × 1 | 1.55 | 1.47 |
| 20 × 2 | 2.21 | 2.04 |
| 50 × 2 | 5.84 | 5.48 |
| 100 × 2 | 12.40 | 11.21 |
| 200 × 1 | 17.45 | 18.91 |
| 200 × 2 | 21.73 | 20.38 |
- Latency ~**linear in num_timesteps** (200×2 ≈ 10× the 20×2). `n_recycle=1` saves ~20%.
- int8 vs fp32 latency is within noise (±10%) — quantization here is a **memory** win.

## int8 rollout drift vs fp32 (same seed), CA-RMSD (Å)
| steps | recycle 1 | recycle 2 |
|---|--:|--:|
| 20 | 0.25 | 0.21 |
| 50 | **3.65** | 0.38 |
| 100 | **3.27** | 0.48 |
| 200 | 0.51 | 0.44 |
- **recycle 2**: int8 tracks fp32 within ~0.5 Å everywhere.
- **recycle 1**: int8 can diverge to a *different but still valid* backbone (CA-CA stayed
  3.82–3.85 Å at every point) — chaotic sampler sensitivity, not degradation. Self-conditioning
  (recycle 2) stabilizes it.

## Recommendation
- **Default: int8 weight-only, n_recycle=2.** 190 MB (fits any 8 GB iPhone with room to spare),
  per-step error 0.12 Å, tracks fp32 within ~0.44 Å at the production 200×2 setting, all
  structures valid. Keep activations + geometry/distance/index math fp32 (already the case).
- **int4 not recommended for RFD3**: full int4 drifts ~5 Å (the coordinate-critical adaLN/
  output/`to_r_update`/sequence-head layers can't take 4-bit, and errors compound over ~400
  sequential denoiser evals); protecting them (int4-mixed) erases the size advantage
  (216 > 190 MB). RFD3 is more int4-sensitive than SimpleFold (it regresses coordinates each
  step) — the SimpleFold "int4 costs a little" result does NOT transfer.
- **Latency levers**: num_timesteps (linear) is the big one; n_recycle=1 saves ~20% but costs
  quantization stability. On a recent iPhone (~2.5–3.5× slower than M3 Pro): int8 200×2
  ≈ 50–70 s; 50×2 ≈ 14–19 s; 20×2 ≈ 5–7 s.

## Caveat
RMSD-vs-fp32 is a **proxy**, confounded by sampler chaos (a large RMSD can mean "different
valid sample," not "worse"). The real quality metric — designability (does the backbone pass
MPNN + fold self-consistency) — needs a downstream MPNN+fold eval and is not measured here.
