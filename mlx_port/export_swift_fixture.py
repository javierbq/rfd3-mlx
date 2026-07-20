"""Export golden-vector fixtures for the mlx-swift parity harness (M3) as a
safetensors file the Swift side loads with MLX.loadArrays. Includes the sequence_head
and diffusion_transformer block I/O captured in the oracle."""
from pathlib import Path
import numpy as np
import mlx.core as mx

H = Path(__file__).resolve().parent.parent
z = {k: v for k, v in np.load(H / "oracle/oracle_uncond50.npz").items()}


def f32(a): return mx.array(np.asarray(a).astype("float32"))
def i32(a): return mx.array(np.asarray(a).astype("int32"))


fix = {
    # sequence_head: A_I -> (logits, indices)
    "seqhead.A_I":      f32(z["blocks/sequence_head/in_kwargs/A_I"]),
    "seqhead.logits":   f32(z["blocks/sequence_head/out/0"]),
    "seqhead.idx":      i32(z["blocks/sequence_head/out/1"]),
    # diffusion_transformer: (A_I,S_I,Z_II, dt_indices) -> out
    "dit.A_I":          f32(z["blocks/diffusion_transformer/in_args/0"]),
    "dit.S_I":          f32(z["blocks/diffusion_transformer/in_args/1"]),
    "dit.Z_II":         f32(z["blocks/diffusion_transformer/in_args/2"]),
    "dit.indices":      i32(z["dt_indices"]),
    "dit.out":          f32(z["blocks/diffusion_transformer/out"]),
}
out = H / "weights" / "swift_fixture.safetensors"
mx.save_safetensors(str(out), fix)
print(f"wrote {out} with {len(fix)} arrays:")
for k, v in fix.items():
    print(f"  {k:16s} {tuple(v.shape)} {v.dtype}")
