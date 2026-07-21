"""Export the albumin-binder fixture for (a) the Swift parity CLI and (b) the iOS app
bundle: full feats, the noised input Xn + t, coord_to_be_noised (target coords, binder=0),
and the golden per-step denoiser output. Small (feats are compact); bundled with the app."""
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
fix["Xn"] = cvt(z["Xn"])
fix["t"] = cvt(z["t"])
fix["coord_to_be_noised"] = cvt(z["coord_to_be_noised"])
fix["dm.X_L"] = cvt(z["dm_out/X_L"])
fix["dm.sequence_indices_I"] = cvt(z["dm_out/sequence_indices_I"])
for k in ["Q_L_init", "C_L", "P_LL", "S_I", "Z_II"]:
    fix["init." + k] = cvt(z["init_out/" + k])
fix["dt_indices"] = cvt(z["dt_indices"])
fix["enc.indices"] = cvt(z["blocks/encoder/in_kwargs/indices"])

out = H / "weights" / "swift_binder.safetensors"
mx.save_safetensors(str(out), fix)
sz = out.stat().st_size / 1e6
print(f"wrote {out} with {len(fix)} arrays ({sz:.1f} MB)")
print("  L atoms =", fix["feats.atom_to_token_map"].shape[0],
      " I tokens =", int(fix["feats.atom_to_token_map"].max()) + 1,
      " motif atoms =", int(np.asarray(z["feats/is_motif_atom_with_fixed_coord"]).sum()))
