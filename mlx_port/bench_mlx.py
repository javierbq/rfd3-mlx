"""Benchmark the MLX RFD3 rollout (warmup + reps). Also decomposes the per-step
numpy create_attention_indices host round-trip (nn_only reuses a fixed index set
-> times pure MLX compute; not a valid structure, timing only)."""
import argparse, time
from pathlib import Path
import numpy as np
import mlx.core as mx

import rfd3_mlx as R
from token_init import TokenInitializer
from geom import create_attention_indices

AP = argparse.ArgumentParser()
AP.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
AP.add_argument("--steps", type=int, default=200)
AP.add_argument("--recycle", type=int, default=2)
AP.add_argument("--reps", type=int, default=3)
AP.add_argument("--mode", default="full", choices=["full", "nn_only"])
args = AP.parse_args()
mx.set_default_device(mx.gpu if args.device == "gpu" else mx.cpu)

H = Path(__file__).resolve().parent.parent
z = {k: v for k, v in np.load(H / "oracle/oracle_uncond50.npz").items()}
feats = {k[6:]: z[k] for k in z if k.startswith("feats/")}
w = mx.load(str(H / "weights/rfd3_core.safetensors"))
tok_idx = np.asarray(feats["atom_to_token_map"]).astype(np.int64)
L = tok_idx.shape[0]; I = int(tok_idx.max()) + 1

ti = TokenInitializer(w, "token_initializer", 2, 16)
dm = R.DiffusionModule(w, sigma_data=16, n_recycle=args.recycle, n_head_atom=4)
sch = R.__dict__  # unused
dt_idx = mx.array(np.tile(np.arange(I)[None, None, :], (1, I, 1)))

# EDM schedule
t = np.linspace(0, 1, args.steps); a, b = 160 ** (1/7), (4e-4) ** (1/7)
schedule = (16 * (a + t * (b - a)) ** 7).astype(np.float64)


def rollout():
    mx.random.seed(0)
    init_out = ti(feats)
    X = mx.zeros((1, L, 3)) + float(schedule[0]) * mx.random.normal((1, L, 3))
    fixed_idx = None
    for c0, c1 in zip(schedule, schedule[1:]):
        g = 0.6 if c1 > 1.0 else 0.0
        th = c0 * (g + 1)
        eps = 1.003 * float(np.sqrt(max(th**2 - c0**2, 0.0))) * mx.random.normal((1, L, 3))
        Xn = X + eps
        if args.mode == "full":
            ai = mx.array(create_attention_indices(feats, 128, 2, np.asarray(Xn)))
        else:
            if fixed_idx is None:
                fixed_idx = mx.array(create_attention_indices(feats, 128, 2, np.asarray(Xn)))
            ai = fixed_idx
        out = dm(Xn, mx.array(np.full((1,), th, "float32")), feats, init_out, ai, dt_idx)
        X = Xn + 1.5 * (c1 - th) * (Xn - out["X_L"]) / th
        mx.eval(X)
    return X


rollout()  # warmup
ts = []
for _ in range(args.reps):
    t0 = time.time(); rollout(); ts.append(time.time() - t0)
ts = np.array(ts)
print(f"=== MLX [{args.device}] mode={args.mode}  {args.steps} steps x {args.recycle} recycle, 50-res ===")
print(f"reps={len(ts)}  per-design: mean {ts.mean():.2f}s  min {ts.min():.2f}s  "
      f"({ts.mean()/args.steps*1000:.1f} ms/step)")
