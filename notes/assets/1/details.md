# Entry 1 — Detailed Log: RFD3 → MLX port (M0 + M1)

## Goal
Port RFdiffusion3 (RosettaCommons `foundry/models/rfd3`, 168M-param all-atom protein
diffusion model) to Apple MLX as the first step toward running it on iPhone/iPad, via the
validate-in-Python-first strategy (mirrors the ProteinMPNN-iOS port).

## Environment
- Machine: Apple M3 Pro, 38.6 GB unified memory, macOS (arm64)
- Python 3.12 venv (`rfd3-ios/.venv`)
- torch 2.13.0 (MPS available), `rc-foundry[rfd3]`, atomworks
- mlx 0.32.0 / mlx-metal 0.32.0, safetensors 0.8.0
- Xcode 26.4, Swift 6.3 (for the future mlx-swift step)
- RFD3 checkpoint: `rfd3_foundry_2025_12_01_remapped.ckpt` (2.69 GB) from
  files.ipd.uw.edu; deployable model = 168,038,994 params (checkpoint = model + EMA
  shadow + Adam optimizer state).

## Command history
```bash
# --- M0: reference oracle ---
uv venv --python 3.12 .venv
uv pip install "rc-foundry[rfd3]" mlx safetensors
# download checkpoint -> checkpoints/rfd3_latest.ckpt
python milestone0_oracle.py --name uncond50 --length 50 --timesteps 20 --n_recycle 2 --seed 0
#   -> runs RFD3 on a 50-res unconditional monomer (CPU fp32),
#      captures oracle/oracle_uncond50.npz (feats, init_out, every block in/out, dm_out)

# --- M1: weight export + MLX reimplementation ---
python export_weights.py            # -> weights/rfd3_core.safetensors (672MB fp32, 807 tensors)
cd mlx_port
python parity.py --block all        # all blocks pass vs oracle (see parity_results.txt)
python gen_demo.py --steps 200 --recycle 2 --device gpu   # end-to-end generation
```

## Architecture (from code) & port map
- MLX modules in `mlx_port/`:
  - `rfd3_mlx.py`: foundational ops (Linear, RMSNorm eps=finfo(f32), SwiGLU), attention
    (full + sparse gather), AdaLN, ConditionedTransition, TransformerBlock,
    DiffusionTransformer (18 blocks), LocalAtomTransformer (encoder), Pairformer
    (no-triangle), DiffusionTokenEncoder, GatedCrossAttention + Upcast/Downcast, Decoder,
    SequenceHead, DiffusionModule (per-step forward + 2× recycle + self-conditioning).
  - `token_init.py`: TokenInitializer (OneDFeatureEmbedder, RelPosEncoding×2,
    SinusoidalDistEmbed, PositionPairDistEmbedder, atom-pair P_LL, pooling).
  - `geom.py`: create_attention_indices (build_index_mask + kNN topk).
  - `sampler.py`: EDM diffusion sampler (AF3 noise schedule + update rule).
  - `parity.py`: harness comparing each block to the oracle fixture.

## Key correctness findings (caught by the parity harness)
1. `nn.RMSNorm` default eps = finfo(float32).eps ≈ 1.19e-7 (NOT 1e-5).
2. The oracle's PairformerBlock secretly ran in bfloat16 (hardcoded `force_bfloat16=True`
   + CPU autocast), leaving a ~2.7e-4 artifact that amplified through the 18-block DiT to a
   misleading 6.6e-3 end-to-end error. Confirmed the MLX port matched an independent fp64
   computation — the port was correct, the oracle was imprecise. Disabling that cast at
   class-init in milestone0_oracle.py gave a clean fp32 gold; whole-module error dropped
   6.6e-3 → 8e-6. (bf16 in the pairformer is a deployment precision choice, deferred to M2.)
3. `process_single_l/m` are Sequential(ReLU, Linear) — dropping the ReLU gave P_LL rel 0.5;
   with it, 3e-7.
4. atom14 ⇒ uniform 14 atoms/token ⇒ atom↔token grouping and pairwise pooling are reshapes.
5. Self-conditioning distogram uses sigma_data=1 (vs 16 for the internal distogram).

## Results
See `parity_results.txt` for the full table. Summary: every learned block rel ~1e-6;
full network feats→dm_out coords rel 6.9e-6 with 100% sequence-index agreement;
create_attention_indices exact (0/700 rows differ).

Generation (gen_demo.py, 200 steps × 2 recycle, M3 Pro GPU):
- wall-clock 20.98 s (~105 ms/step; includes unoptimized per-step numpy index regen)
- output: 700 atoms, all finite, |coord|max 21.1 Å
- CA–CA adjacent distance mean 3.82 Å (range 3.76–3.88; physical ≈ 3.8 Å)
- sequence (50 aa): MGALTDMQVNSSGAVTTITSTYAVDGANQLTVTTTLEGDNTQVATSLSEN

## Caveats / follow-ups
- Sampler uses MLX RNG ⇒ independent valid sample, not a bit-match of the oracle's
  stochastic trajectory (schedule/denoiser/indices are all verified deterministically).
- Token attention set to full (correct for L ≤ token n_keys; wire real n_keys for large N).
- Per-step index regen round-trips to numpy — optimize to pure-MLX for speed.
- Open flag: confirm whether official inference ships `model.*` or `shadow.*` (EMA) weights
  (export currently uses `model.*`, self-consistent with the oracle).

## Output files
- `weights/rfd3_core.safetensors` (672 MB, not tracked) — deployable fp32 weights
- `oracle/oracle_uncond50.npz` (108 MB, not tracked) — gold fixture
- `mlx_port/*.py` — the MLX port (tracked, git 8053523)
