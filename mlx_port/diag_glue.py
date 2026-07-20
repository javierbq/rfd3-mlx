"""Localize the diffusion-module glue discrepancy by comparing each pre-recycle
intermediate to the captured block inputs."""
import sys
from pathlib import Path
import mlx.core as mx
import numpy as np
mx.set_default_device(mx.cpu)
sys.path.insert(0, str(Path(__file__).parent))
import rfd3_mlx as R

H = Path(__file__).resolve().parent.parent
orc = {k: v for k, v in np.load(H / "oracle/oracle_uncond50.npz").items()}
w = mx.load(str(H / "weights/rfd3_core.safetensors"))
a = mx.array


def cmp(name, m, ref):
    m = np.asarray(m); ref = np.asarray(ref)
    d = np.abs(m.astype(np.float64) - ref.astype(np.float64))
    print(f"  {name:26s} max|d|={d.max():.3e} rel={d.max()/(np.abs(ref).max()+1e-12):.2e} shape={m.shape}")


feats = {k[6:]: orc[k] for k in orc if k.startswith("feats/")}
init_out = {k.split("/", 1)[1]: orc[k] for k in orc if k.startswith("init_out/")}
Xn = a(orc["Xn"]); t = a(orc["t"])
dm = R.DiffusionModule(w, sigma_data=16, n_recycle=2)

tok_idx = np.asarray(feats["atom_to_token_map"]); I = int(tok_idx.max()) + 1; L = tok_idx.shape[0]; D = 1
Q_L_init = a(init_out["Q_L_init"]); C_L0 = a(init_out["C_L"]); P_LL = a(init_out["P_LL"])
S_I0 = a(init_out["S_I"])
maskL = a((~np.asarray(feats["is_motif_atom_with_fixed_coord"])).astype("float32"))
t_L = t[:, None] * maskL[None, :]
maskI = a((~np.asarray(feats["is_motif_token_with_fully_fixed_coord"])).astype("float32"))
t_I = t[:, None] * maskI[None, :]
R_noisy_L = dm.scale_in(Xn, t_L)

A_I = R.token_mean_pool(R.linear(R_noisy_L, dm.pa_lin), I)
S_I = dm.downcast_c(C_L0[None], S_I0[None])
Q_L = Q_L_init[None] + R.linear(R_noisy_L, dm.process_r)
C_L = C_L0[None] + dm.process_time(t_L, 0)
S_I = S_I + dm.process_time(t_I, 1)
C_L = C_L + R.linear(R.rms_norm(C_L, dm.pc_ln), dm.pc_lin)

print("pre-encoder:")
cmp("Q_L -> encoder.in[0]", Q_L, orc["blocks/encoder/in_args/0"])
cmp("C_L -> encoder.in[1]", C_L, orc["blocks/encoder/in_args/1"])
cmp("P_LL -> encoder.in[2]", P_LL, orc["blocks/encoder/in_args/2"])

Q_L = dm.encoder(Q_L, C_L, P_LL, a(orc["blocks/encoder/in_kwargs/indices"]))
A_I = dm.downcast_q(Q_L, A_I, S_I)
print("post-encoder / downcast_q:")
cmp("Q_L -> decoder.in[3]", Q_L, orc["blocks/decoder/in_args/3"])
cmp("A_I -> DiT.in[0]", A_I, orc["blocks/diffusion_transformer/in_args/0"])
cmp("S_I -> dtok.S_init_I", S_I, orc["blocks/diffusion_token_encoder/in_kwargs/S_init_I"])
cmp("C_L -> decoder.in[4]", C_L, orc["blocks/decoder/in_args/4"])

print("\n=== recycle loop ===")
is_ca = np.asarray(feats["is_ca"]); ca = a(np.where(is_ca)[0])
dt_idx = a(orc["blocks/encoder/in_kwargs/indices"]); dtok_idx = a(orc["dt_indices"])
attn_idx = a(orc["blocks/encoder/in_kwargs/indices"])
Z_II = a(init_out["Z_II"])[None]
D_II_self = None
for it in range(2):
    S_I2, Z_II2 = dm.dtok(dm.scale_in(Xn, t), S_I, Z_II, is_ca, D_II_self=D_II_self)
    if it == 0:
        cmp("rec0 dtok.S_I", S_I2, orc["blocks/diffusion_token_encoder/out/0"])
        cmp("rec0 dtok.Z_II", Z_II2, orc["blocks/diffusion_token_encoder/out/1"])
    A_I2 = dm.dit(A_I, S_I2, Z_II2, dtok_idx)
    if it == 0:
        cmp("rec0 DiT.out", A_I2, orc["blocks/diffusion_transformer/out"])
    A_I3, Q_L2 = dm.decoder(A_I2, S_I2, Q_L, C_L, P_LL, attn_idx)
    if it == 0:
        cmp("rec0 dec.A_I", A_I3, orc["blocks/decoder/out/0"])
    R_upd = R.linear(R.rms_norm(Q_L2, dm.tor_ln), dm.tor_lin)
    X_out = dm.scale_out(R_upd, Xn, t_L)
    logits, idx = dm.seq_head(A_I3)
    R_ca = mx.take(X_out, ca, axis=1)
    D_II_self = R.bucketize_distogram(R_ca, sigma_data=1, n_bins=65)
    print(f"  [it{it}] X_out max={float(mx.max(mx.abs(X_out))):.3f}  D_II_self sum={float(mx.sum(D_II_self)):.0f}")
cmp("FINAL X_L vs dm_out", X_out, orc["dm_out/X_L"])
