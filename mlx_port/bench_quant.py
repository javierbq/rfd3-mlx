"""
M2 quantization + latency/quality sweep for the MLX RFD3 port.
- Weight sizes at fp32 / int8 / int4 (weight-only PTQ, group_size 64).
- Fidelity (deterministic single-step full-network output vs fp32).
- Sweep precision x num_timesteps x n_recycle: latency + RMSD-drift-vs-fp32
  (same seed => identical noise => weights are the only variable) + CA-CA validity.
"""
import argparse, time
from pathlib import Path
import numpy as np
import mlx.core as mx

import rfd3_mlx as R
from token_init import TokenInitializer
from sampler import Sampler

mx.set_default_device(mx.gpu)
H = Path(__file__).resolve().parent.parent
z = {k: v for k, v in np.load(H / "oracle/oracle_uncond50.npz").items()}
feats = {k[6:]: z[k] for k in z if k.startswith("feats/")}
W32 = mx.load(str(H / "weights/rfd3_core.safetensors"))
PREC = [(None, "fp32"), (8, "int8"), (4, "int4"), (4, "int4mix")]
QW = {}
for bits, lab in PREC:
    keep = R.SENSITIVE if lab == "int4mix" else ()
    QW[lab] = R.quantize_weights(W32, bits, keep_fp32=keep)


def ca(X):
    return np.asarray(X)[0][np.asarray(feats["is_ca"]).astype(bool)]


def rmsd(a, b):
    return float(np.sqrt(((a - b) ** 2).sum(-1).mean()))


def cadist(X):
    c = ca(X); d = np.linalg.norm(np.diff(c, axis=0), axis=1); return d.mean(), d.min(), d.max()


# ---------- 1. sizes ----------
print("=== weight sizes (168M params) ===")
for _, lab in PREC:
    wb = R.weight_bytes(QW[lab]); m = QW[lab].get("__quant_meta__")
    extra = f"  ({m['n_quant']} quantized / {m['n_fp']} fp32)" if m else ""
    print(f"  {lab:5s}: {wb/1e6:7.1f} MB  ({wb/168_038_994:.2f} bytes/param){extra}")

# ---------- 2. fidelity: deterministic single-step full-network output vs fp32 ----------
print("\n=== fidelity: full-network per-step output vs fp32 (deterministic) ===")
Xn = mx.array(z["Xn"]); t = mx.array(z["t"])
attn_idx = mx.array(z["blocks/encoder/in_kwargs/indices"]); dt_idx = mx.array(z["dt_indices"])


def full_net(w):
    ti = TokenInitializer(w, "token_initializer", 2, 16)
    dm = R.DiffusionModule(w, sigma_data=16, n_recycle=2, n_head_atom=4)
    o = dm(Xn, t, feats, ti(feats), attn_idx, dt_idx)
    mx.eval(o["X_L"], o["sequence_logits_I"])
    return o


ref = full_net(QW["fp32"])
ref_ca = np.asarray(ref["X_L"])[0][np.asarray(feats["is_ca"]).astype(bool)]
for _, lab in PREC:
    if lab == "fp32":
        continue
    o = full_net(QW[lab])
    q_ca = np.asarray(o["X_L"])[0][np.asarray(feats["is_ca"]).astype(bool)]
    dcoord = float(np.abs(np.asarray(o["X_L"]) - np.asarray(ref["X_L"])).max())
    ca_rmsd = rmsd(q_ca, ref_ca)
    seq = float((np.asarray(o["sequence_indices_I"]) == np.asarray(ref["sequence_indices_I"])).mean())
    print(f"  {lab}: CA-RMSD vs fp32 {ca_rmsd:.3f} A | max|dcoord| {dcoord:.3f} | seq agree {seq*100:.0f}%")

# ---------- 3. sweep ----------
ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, nargs="+", default=[50, 200])
ap.add_argument("--recycle", type=int, nargs="+", default=[1, 2])
args, _ = ap.parse_known_args()
SWEEP_PREC = ["fp32", "int8"]   # int4/int4mix are dominated (see fidelity) -> skip in rollout grid
print("\n=== sweep: latency + RMSD-drift-vs-fp32 (same seed) + CA-CA ===")
print(f"{'steps':>5} {'recyc':>5} {'prec':>5} {'time(s)':>8} {'ms/step':>8} "
      f"{'RMSDvsfp32':>11} {'CA-CA mean':>10}")
for st in args.steps:
    for rc in args.recycle:
        ref_ca_roll = None
        for lab in SWEEP_PREC:
            s = Sampler(QW[lab], num_timesteps=st, n_recycle=rc, seed=0)
            s.generate(feats, D=1)  # warmup
            t0 = time.time(); out = s.generate(feats, D=1); mx.eval(out["X_L"]); dt = time.time() - t0
            c = ca(out["X_L"])
            if lab == "fp32":
                ref_ca_roll = c; drift = "-"
            else:
                drift = f"{rmsd(c, ref_ca_roll):.3f}"
            m, mn, mx_ = cadist(out["X_L"])
            print(f"{st:>5} {rc:>5} {lab:>5} {dt:>8.2f} {dt/st*1000:>8.1f} {drift:>11} {m:>10.2f}")
