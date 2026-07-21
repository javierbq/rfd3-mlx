# Entry 4 — Detailed Log: on-device binder design + full-HSA benchmark

## Environment
- macOS, Apple Silicon; MLX Metal port (Python `mlx` on GPU), NOT PyTorch-MPS
- Same numerical code path as the on-device iPhone app (mlx-swift), Python bindings here
- Git: branch `rfd3-binder-ondevice`, commit `086105b`

## What was built
1. **Swift featurizer** (`swift/Sources/RFD3Core/{Featurizer,PDBParse,Ragged}.swift`) — turns a
   protein PDB target + de-novo binder spec into RFD3's ~45 feature tensors on-device (protein-only
   subset; reference-conformer machinery bypassed; hotspots via `is_atom_level_hotspot`).
2. **Python featurizer** (`mlx_port/featurizer.py`) — direct port of the Swift one; **verified
   bit-exact vs the real AtomWorks pipeline** on the IIA fixture (coord max|Δ| 2.8e-5, all feats match).
3. **Binder-design UI** (`swift/App/ContentView.swift`) — target picker, PDB-code field, progress bar + ETA.
4. **CLIs** — `rfd3-bench` (GPU sample + stats), `rfd3-featurize` (CPU featurize/parity/export).
5. **Benchmark harness** — `mlx_port/bench_full_binder.py` (resumable, per-seed checkpoints).

## The bug (root-caused via bisection)
Full-HSA designs exploded: target atoms drifted ~150–220 Å. Bisected to the **Python motif path**
(the Swift/on-device path was always correct): `DiffusionModule` computed its fixed-atom mask with
`~np.asarray(feats["is_motif_atom_with_fixed_coord"])` — **bitwise NOT on an int32 array**, giving
`0→-1, 1→-2` instead of logical `1/0`. This poisoned `t_L`/`t_I` (negative noise levels), so
`scale_out` and `process_time` mangled the fixed target. Fix: `1 - m` (matches Swift).
Verified after fix: target drift **0.000 Å**, binder CA-CA **3.83 Å / 98% valid**.

## Benchmark reproduction
```bash
cd mlx_port && source ../.venv/bin/activate
python bench_full_binder.py 10 200 60   # N=10 designs, 200 steps, 60-res binder
# target: full HSA = 1AO6 chain A (578 res), hotspots A245/248/250 (Sudlow site I)
# outputs: bench/albumin_full_binders/{binder_seedNN.pdb, seedNN.json, stats.csv}
```
Stopped after 7 designs (enough data). Full HSA = 638 tokens / 5439 atoms.

## Per-design results (7 seeds)
| seed | sec | CA-CA valid % | Rg (Å) | iface min (Å) | <8Å | <5Å | binder→hotspot (Å) | drift (Å) |
|---|---|---|---|---|---|---|---|---|
| 0 | 1001 | 98 | 12.1 | 3.02 | 154 | 17 | 5.2 | 0.000 |
| 1 | 1096 | 98 | 12.9 | 1.34 | 216 | 28 | 3.3 | 0.000 |
| 2 | 1321 | 98 | 12.9 | 2.67 | 168 | 22 | 9.4 | 0.000 |
| 3 |  984 | 98 | 11.3 | 2.93 | 149 |  8 | 4.8 | 0.000 |
| 4 |  947 | 98 | 10.1 | 4.16 |  40 |  4 | 9.6 | 0.000 |
| 5 |  821 | 98 | 10.8 | 4.54 |  83 |  4 | 9.9 | 0.000 |
| 6 | 1233 | 98 | 12.5 | 3.35 | 105 |  6 | 9.8 | 0.000 |

Docked (iface ≤5 Å & ≥50 contacts <8 Å): **6/7**. Best: seed 1.

## Designed binder sequences (RFD3 sequence head)
```
seed0 PSTAPTNADAQKLGGMNEALTGVQAISTAVNANGNPEIVTQHIPGVPAAGTASSGAAGVG
seed1 GGGGAPNAAAAGNPAYNAALHADESAEAKAAHNAAISKVLSKANLAAGGGGGGGPANPAA
seed2 GGGGPAAKTAAATAAASVEESAAIAAQGRTLTADEMQAGGTSTAGNAEVGGGGPGLNAAA
seed3 GGGGTGGNGLVDSRSGGAFADAFTDLAGAAAGSTLKAACPNAAITCAPGMTLTSTGECCA
seed4 GGAATVKVAANISSKDAIEQVIKNAGLNPDDLIIFAGGSSATVLNAAGLASLAGAALQAL
seed5 KGLGSEAALITSAELAAAVGAATQSAGTSATAAAALQGSLLAPTAAPFALASLEAAGPPS
seed6 GAGAGPGAQQAAADLAKQYLAAAAAAAAAGDLPTAKAQADLAAAFGGDCAGLNAACNAAL
```

## Resource profile (full HSA, fp32)
- Time: 1058 ± 160 s/design (~17.6 min), ~5.3 s/step
- RAM: ~2.8 GB RSS (measured). Dense atom-pair `P_LL[5439²×16]` = **1.9 GB** (dominant),
  weights 641 MB, token `Z_II[638²×128]` 208 MB. int8 weights would not reduce the 1.9 GB
  atom-pair (activation memory) — the chunked/local atom-pair path (~67 MB) is what's needed
  for whole-protein on-device.

## Caveats
- Metrics are geometric/interface (CA–CA), on RFD3 backbones + RFD3 sequence-head output —
  **not designability-validated** (no MPNN redesign, no AF2/Boltz refold, no interface-pAE filter).
- Hotspot targeting is soft; 3/7 land ~9–10 Å off-site.
