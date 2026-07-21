"""Lean albumin-binder fixture for the iOS app bundle: just feats.* + coord_to_be_noised
(the target coords). No init/indices/golden — those are only for the parity CLI. Small (<5 MB)."""
from pathlib import Path
import numpy as np
import mlx.core as mx

H = Path(__file__).resolve().parent.parent
z = {k: v for k, v in np.load(H / "oracle/oracle_albumin_binder.npz").items()}


def cvt(a):
    a = np.asarray(a)
    if a.dtype == bool or np.issubdtype(a.dtype, np.integer):
        return mx.array(a.astype("int32"))
    return mx.array(a.astype("float32"))


fix = {}
for k in z:
    if k.startswith("feats/"):
        fix["feats." + k[len("feats/"):]] = cvt(z[k])
fix["coord_to_be_noised"] = cvt(z["coord_to_be_noised"])

out = H / "swift" / "Resources" / "albumin_binder.safetensors"
out.parent.mkdir(parents=True, exist_ok=True)
mx.save_safetensors(str(out), fix)
print(f"wrote {out} ({out.stat().st_size/1e6:.2f} MB, {len(fix)} arrays)")
