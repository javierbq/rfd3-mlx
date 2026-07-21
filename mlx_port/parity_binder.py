"""
M4 parity harness — verify the MLX port on the ALBUMIN BINDER fixture (160 tokens,
sparse token attention, motif/target atoms with fixed coords).

Checks, vs the captured PyTorch oracle (oracle_albumin_binder.npz):
  1. atom-level attn indices at scale (2240 atoms, n_seq=2)   [geometry]
  2. token-level dt_indices (160 tokens, k=128 SPARSE, n_seq=32) [NEW regime]
  3. whole per-step denoiser dm_out (coords + sequence)         [network @ scale]

The DiffusionModule now computes token indices internally per recycle (from
X_noisy[is_ca] / X_L_self[is_ca]); dt_idx arg is ignored.

Usage:  python mlx_port/parity_binder.py
"""
from pathlib import Path

import mlx.core as mx
import numpy as np

mx.set_default_device(mx.cpu)   # correctness check on CPU (remove Metal fp32 drift)

HERE = Path(__file__).resolve().parent.parent
ORACLE = HERE / "oracle" / "oracle_albumin_binder.npz"
WEIGHTS = HERE / "weights" / "rfd3_core.safetensors"

import rfd3_mlx as R  # noqa: E402
from token_init import TokenInitializer  # noqa: E402
from geom import create_attention_indices  # noqa: E402


def a(x):
    return mx.array(x)


def report(name, mlx_out, ref, atol=1e-4, rtol=1e-4):
    mo = np.asarray(mlx_out, dtype=np.float64)
    rf = np.asarray(ref, dtype=np.float64)
    assert mo.shape == rf.shape, f"{name}: shape {mo.shape} vs {rf.shape}"
    d = np.abs(mo - rf)
    md, mean = float(d.max()), float(d.mean())
    scale = float(np.abs(rf).max()) + 1e-12
    rel = md / scale
    ok = (md <= atol) or (rel <= rtol)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:28s} max|d|={md:.3e} mean|d|={mean:.3e} "
          f"rel={rel:.2e} shape={mo.shape}")
    return ok


def set_match(name, got, ref):
    """Compare [1,L,k] neighbor indices as per-row SETS (kNN ties can reorder)."""
    got = np.asarray(got); ref = np.asarray(ref)
    assert got.shape == ref.shape, f"{name}: {got.shape} vs {ref.shape}"
    L = ref.shape[1]
    ndiff = sum(1 for i in range(L) if set(got[0, i]) != set(ref[0, i]))
    ok = ndiff == 0
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:28s} rows_diff={ndiff}/{L} shape={got.shape}")
    return ok


def main():
    z = np.load(ORACLE)
    orc = {k: z[k] for k in z.files}
    w = mx.load(str(WEIGHTS))
    feats = {k[len("feats/"):]: orc[k] for k in orc if k.startswith("feats/")}
    I = int(np.asarray(feats["atom_to_token_map"]).max()) + 1
    L = np.asarray(feats["atom_to_token_map"]).shape[0]
    nmotif = int(np.asarray(feats["is_motif_atom_with_fixed_coord"]).sum())
    print(f"albumin binder: L={L} atoms, I={I} tokens, motif(fixed) atoms={nmotif}")
    print(f"oracle arrays: {len(orc)} | weight tensors: {len(w)}")

    Xn = orc["Xn"]
    is_ca = np.asarray(feats["is_ca"]).astype(bool)
    ca_np = np.where(is_ca)[0]

    allok = True

    print("\n== atom-level attn indices (n_seq=2, k=128 sparse over 2240 atoms) ==")
    got_atom = create_attention_indices(feats, 128, 2, Xn)      # [1,L,128]
    allok &= set_match("atom_attn_indices", got_atom, orc["blocks/encoder/in_kwargs/indices"])

    print("\n== token-level dt_indices (n_seq=32, k=128 SPARSE over 160 tokens) ==")
    tok_ca = np.asarray(Xn)[0][ca_np]                            # [I,3]
    got_tok = create_attention_indices(feats, 128, 32, tok_ca, tok_idx=np.arange(I))
    print(f"  (token attn is sparse: k={got_tok.shape[-1]} of I={I})")
    allok &= set_match("token_dt_indices", got_tok, orc["dt_indices"])

    print("\n== token_initializer (feats -> init_out) ==")
    ti = TokenInitializer(w, "token_initializer", n_pairformer=2, n_head=16)
    init_out = ti(feats)
    mx.eval(*init_out.values())
    for key in ["Q_L_init", "C_L", "P_LL", "S_I", "Z_II"]:
        allok &= report(f"init.{key}", init_out[key], orc[f"init_out/{key}"])

    print("\n== whole per-step denoiser dm_out (coords + sequence) ==")
    t = a(orc["t"])
    attn_idx = a(orc["blocks/encoder/in_kwargs/indices"])
    dm = R.DiffusionModule(w, sigma_data=16, n_recycle=2, n_head_atom=4)
    out = dm(a(Xn), t, feats, init_out, attn_idx, None)   # dt_idx computed internally
    mx.eval(out["X_L"], out["sequence_logits_I"], out["sequence_indices_I"])
    allok &= report("dm.X_L (coords)", out["X_L"], orc["dm_out/X_L"])
    allok &= report("dm.sequence_logits", out["sequence_logits_I"], orc["dm_out/sequence_logits_I"])
    mi = np.asarray(out["sequence_indices_I"]); ri = np.asarray(orc["dm_out/sequence_indices_I"])
    agree = float((mi == ri).mean())
    print(f"  [{'PASS' if agree==1.0 else 'FAIL'}] {'dm.sequence_indices':28s} top1={agree*100:.1f}%")
    allok &= (agree == 1.0)

    print("\nRESULT:", "ALL PASS ✓" if allok else "FAILURES ✗")


if __name__ == "__main__":
    main()
