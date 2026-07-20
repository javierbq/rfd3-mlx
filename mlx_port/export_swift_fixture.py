"""Export golden-vector fixtures for the mlx-swift parity harness (M3) as a
safetensors file the Swift side loads with MLX.loadArrays. Covers every block:
full feats, token_initializer init_out, and each diffusion-block's captured I/O."""
from pathlib import Path
import numpy as np
import mlx.core as mx

H = Path(__file__).resolve().parent.parent
z = {k: v for k, v in np.load(H / "oracle/oracle_uncond50.npz").items()}


def cvt(a):
    a = np.asarray(a)
    if a.dtype == bool or np.issubdtype(a.dtype, np.integer):
        return mx.array(a.astype("int32"))
    return mx.array(a.astype("float32"))


fix = {}
# --- full feats (feats.<name>) ---
for k in z:
    if k.startswith("feats/"):
        fix["feats." + k[len("feats/"):]] = cvt(z[k])
# --- top-level inputs ---
fix["Xn"] = cvt(z["Xn"]); fix["t"] = cvt(z["t"]); fix["dt_indices"] = cvt(z["dt_indices"])
# --- token_initializer outputs (init_out) ---
for k in ["Q_L_init", "C_L", "P_LL", "S_I", "Z_II"]:
    fix["init." + k] = cvt(z["init_out/" + k])
# --- diffusion module single-step output ---
for k in ["X_L", "sequence_logits_I", "sequence_indices_I"]:
    fix["dm." + k] = cvt(z["dm_out/" + k])
# --- per-block captured I/O ---
B = "blocks/"
pairs = {
    "seqhead.A_I": B + "sequence_head/in_kwargs/A_I",
    "seqhead.logits": B + "sequence_head/out/0", "seqhead.idx": B + "sequence_head/out/1",
    "dit.A_I": B + "diffusion_transformer/in_args/0", "dit.S_I": B + "diffusion_transformer/in_args/1",
    "dit.Z_II": B + "diffusion_transformer/in_args/2", "dit.indices": "dt_indices",
    "dit.out": B + "diffusion_transformer/out",
    "enc.Q_L": B + "encoder/in_args/0", "enc.C_L": B + "encoder/in_args/1",
    "enc.P_LL": B + "encoder/in_args/2", "enc.indices": B + "encoder/in_kwargs/indices",
    "enc.out": B + "encoder/out",
    "dtok.R_L": B + "diffusion_token_encoder/in_kwargs/R_L",
    "dtok.S_init": B + "diffusion_token_encoder/in_kwargs/S_init_I",
    "dtok.Z_init": B + "diffusion_token_encoder/in_kwargs/Z_init_II",
    "dtok.S_out": B + "diffusion_token_encoder/out/0", "dtok.Z_out": B + "diffusion_token_encoder/out/1",
    "dec.A_I": B + "decoder/in_args/0", "dec.S_I": B + "decoder/in_args/1",
    "dec.Q_L": B + "decoder/in_args/3", "dec.C_L": B + "decoder/in_args/4",
    "dec.P_LL": B + "decoder/in_kwargs/P_LL", "dec.indices": B + "decoder/in_kwargs/indices",
    "dec.A_out": B + "decoder/out/0", "dec.Q_out": B + "decoder/out/1",
}
for name, src in pairs.items():
    fix[name] = cvt(z[src])

out = H / "weights" / "swift_fixture.safetensors"
mx.save_safetensors(str(out), fix)
print(f"wrote {out} with {len(fix)} arrays")
