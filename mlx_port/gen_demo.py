"""End-to-end generation demo: feats -> TokenInitializer -> EDM sampler -> structure.
Confirms the full standalone MLX generator runs and produces a finite, physically
plausible backbone. Also reports wall-clock (Mac GPU; extrapolates to iPhone)."""
import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from sampler import Sampler, edm_noise_schedule

H = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--recycle", type=int, default=2)
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    args = ap.parse_args()
    mx.set_default_device(mx.gpu if args.device == "gpu" else mx.cpu)

    z = {k: v for k, v in np.load(H / "oracle/oracle_uncond50.npz").items()}
    feats = {k[6:]: z[k] for k in z if k.startswith("feats/")}
    w = mx.load(str(H / "weights/rfd3_core.safetensors"))

    # schedule sanity vs reference formula
    sch = edm_noise_schedule(args.steps)
    print(f"schedule[0]={sch[0]:.2f} (~s_max*sigma_data=2560) schedule[-1]={sch[-1]:.4f}")

    s = Sampler(w, num_timesteps=args.steps, n_recycle=args.recycle, seed=0)
    t0 = time.time()
    out = s.generate(feats, D=1, verbose=True)
    mx.eval(out["X_L"], out["sequence_indices_I"])
    dt = time.time() - t0

    X = np.asarray(out["X_L"])[0]           # [L,3]
    is_ca = np.asarray(feats["is_ca"])
    ca = X[is_ca]                           # [I,3]
    d_adj = np.linalg.norm(np.diff(ca, axis=0), axis=1)   # consecutive CA-CA
    idx = np.asarray(out["sequence_indices_I"])[0]
    AA = "ARNDCQEGHILKMFPSTWYV"
    # RFD3 restype index -> 1-letter (indices 0..19 are the 20 AAs in this order in AF3 enc; best-effort)
    seq = "".join(AA[i] if i < 20 else "X" for i in idx)

    print(f"\n=== GENERATED (steps={args.steps}, recycle={args.recycle}, {args.device}) ===")
    print(f"wall-clock: {dt:.2f} s  ({dt/args.steps*1000:.1f} ms/step)")
    print(f"atoms={X.shape[0]}  finite={np.isfinite(X).all()}  |coord|max={np.abs(X).max():.1f}")
    print(f"CA-CA adjacent dist: mean={d_adj.mean():.2f} A  min={d_adj.min():.2f}  max={d_adj.max():.2f}  "
          f"(physical ~3.8 A)")
    print(f"sequence ({len(seq)} aa): {seq}")


if __name__ == "__main__":
    main()
