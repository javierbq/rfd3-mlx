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
