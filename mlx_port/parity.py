"""
M1 parity harness — load the PyTorch oracle fixture + exported MLX weights, run
an MLX block, and report max|diff| vs the captured PyTorch output.

Usage:
  python mlx_port/parity.py --block sequence_head
"""
import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

# Parity is a CORRECTNESS check — run MLX on CPU to remove Metal-vs-CPU fp32 kernel
# drift and isolate implementation bugs. (Perf/latency work uses the GPU, in M2.)
mx.set_default_device(mx.cpu)

HERE = Path(__file__).resolve().parent.parent
ORACLE = HERE / "oracle" / "oracle_uncond50.npz"
WEIGHTS = HERE / "weights" / "rfd3_core.safetensors"


def load_oracle():
    z = np.load(ORACLE)
    return {k: z[k] for k in z.files}


def load_weights():
    return mx.load(str(WEIGHTS))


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
    # pass on absolute OR relative tolerance (large-magnitude tensors -> use rel)
    ok = (md <= atol) or (rel <= rtol)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:28s} max|d|={md:.3e} mean|d|={mean:.3e} "
          f"rel={rel:.2e} shape={mo.shape}")
    return ok


import rfd3_mlx as R  # noqa: E402  (same dir; run from mlx_port or with sys.path)
from token_init import TokenInitializer  # noqa: E402
from geom import create_attention_indices  # noqa: E402


def test_sequence_head(orc, w):
    # Block fixtures capture the FIRST recycle's in/out (recycle 0), self-consistent.
    A_I = a(orc["blocks/sequence_head/in_kwargs/A_I"])
    head = R.SequenceHead(w, "diffusion_module.sequence_head")
    logits, indices = head(A_I)
    mx.eval(logits, indices)
    ok1 = report("sequence_head.logits", logits, orc["blocks/sequence_head/out/0"])
    # indices: exact integer agreement
    mi = np.asarray(indices)
    ri = np.asarray(orc["blocks/sequence_head/out/1"])
    agree = float((mi == ri).mean())
    ok2 = agree == 1.0
    print(f"  [{'PASS' if ok2 else 'FAIL'}] {'sequence_head.indices':28s} "
          f"top1_agreement={agree*100:.1f}% shape={mi.shape}")
    return ok1 and ok2


def test_diffusion_transformer(orc, w):
    A_I = a(orc["blocks/diffusion_transformer/in_args/0"])   # [1,50,768]
    S_I = a(orc["blocks/diffusion_transformer/in_args/1"])   # [1,50,384]
    Z_II = a(orc["blocks/diffusion_transformer/in_args/2"])  # [1,50,50,128]
    idx = a(orc["dt_indices"])                               # [1,50,50]
    # sanity: for a 50-mer k==L so the mask is all-True (full dense attention)
    mask = R.indices_to_mask(idx, A_I.shape[1])
    frac = float(np.asarray(mask).mean())
    print(f"  (attn mask density = {frac*100:.0f}%)")
    dit = R.DiffusionTransformer(w, "diffusion_module.diffusion_transformer",
                                 n_block=18, n_head=16)
    out = dit(A_I, S_I, Z_II, idx)
    mx.eval(out)
    return report("diffusion_transformer.out", out,
                  orc["blocks/diffusion_transformer/out"])


def test_encoder(orc, w):
    Q_L = a(orc["blocks/encoder/in_args/0"])     # [1,700,128]
    C_L = a(orc["blocks/encoder/in_args/1"])     # [1,700,128]
    P_LL = a(orc["blocks/encoder/in_args/2"])    # [700,700,16]
    idx = a(orc["blocks/encoder/in_kwargs/indices"])  # [1,700,128]
    enc = R.LocalAtomTransformer(w, "diffusion_module.encoder", n_blocks=3, n_head=4)
    out = enc(Q_L, C_L, P_LL, idx)
    mx.eval(out)
    return report("encoder.out", out, orc["blocks/encoder/out"])


def test_diffusion_token_encoder(orc, w):
    pre = "blocks/diffusion_token_encoder/in_kwargs"
    R_L = a(orc[f"{pre}/R_L"])                 # [1,700,3]
    S_init = a(orc[f"{pre}/S_init_I"])         # [1,50,384]
    Z_init = a(orc[f"{pre}/Z_init_II"])        # [50,50,128]
    is_ca = orc["feats/is_ca"]                 # [700] bool (numpy)
    enc = R.DiffusionTokenEncoder(w, "diffusion_module.diffusion_token_encoder",
                                  sigma_data=16, n_pairformer=2, n_head=16)
    S_I, Z_II = enc(R_L, S_init, Z_init, is_ca, D_II_self=None)
    mx.eval(S_I, Z_II)
    ok1 = report("dtok.S_I", S_I, orc["blocks/diffusion_token_encoder/out/0"])
    ok2 = report("dtok.Z_II", Z_II, orc["blocks/diffusion_token_encoder/out/1"])
    return ok1 and ok2


def test_decoder(orc, w):
    A_I = a(orc["blocks/decoder/in_args/0"])     # [1,50,768]
    S_I = a(orc["blocks/decoder/in_args/1"])     # [1,50,384]
    Q_L = a(orc["blocks/decoder/in_args/3"])     # [1,700,128]
    C_L = a(orc["blocks/decoder/in_args/4"])     # [1,700,128]
    P_LL = a(orc["blocks/decoder/in_kwargs/P_LL"])       # [700,700,16]
    idx = a(orc["blocks/decoder/in_kwargs/indices"])     # [1,700,128]
    dec = R.Decoder(w, "diffusion_module.decoder", n_blocks=3, n_head_atom=4)
    A_out, Q_out = dec(A_I, S_I, Q_L, C_L, P_LL, idx)
    mx.eval(A_out, Q_out)
    ok1 = report("decoder.A_I", A_out, orc["blocks/decoder/out/0"])
    ok2 = report("decoder.Q_L", Q_out, orc["blocks/decoder/out/1"])
    return ok1 and ok2


def test_diffusion_module(orc, w):
    """Whole per-step network end-to-end (encoder + 2x recycle[dtok->DiT->decoder] +
    sequence head), fed the captured token_initializer outputs. This is the 400x/design
    hot path — the core deliverable of the MLX port."""
    Xn = a(orc["Xn"]); t = a(orc["t"])
    feats = {k[len("feats/"):]: orc[k] for k in orc if k.startswith("feats/")}
    init_out = {k.split("/", 1)[1]: orc[k] for k in orc if k.startswith("init_out/")}
    attn_idx = a(orc["blocks/encoder/in_kwargs/indices"])
    dt_idx = a(orc["dt_indices"])
    dm = R.DiffusionModule(w, sigma_data=16, n_recycle=2, n_head_atom=4)
    out = dm(Xn, t, feats, init_out, attn_idx, dt_idx)
    mx.eval(out["X_L"], out["sequence_logits_I"], out["sequence_indices_I"])
    ok1 = report("dm.X_L (coords)", out["X_L"], orc["dm_out/X_L"])
    ok2 = report("dm.sequence_logits", out["sequence_logits_I"], orc["dm_out/sequence_logits_I"])
    mi = np.asarray(out["sequence_indices_I"]); ri = np.asarray(orc["dm_out/sequence_indices_I"])
    agree = float((mi == ri).mean())
    ok3 = agree == 1.0
    print(f"  [{'PASS' if ok3 else 'FAIL'}] {'dm.sequence_indices':28s} top1={agree*100:.1f}%")
    return ok1 and ok2 and ok3


def test_token_initializer(orc, w):
    feats = {k[len("feats/"):]: orc[k] for k in orc if k.startswith("feats/")}
    ti = TokenInitializer(w, "token_initializer", n_pairformer=2, n_head=16)
    out = ti(feats)
    mx.eval(*out.values())
    oks = []
    for key in ["Q_L_init", "C_L", "P_LL", "S_I", "Z_II"]:
        oks.append(report(f"init.{key}", out[key], orc[f"init_out/{key}"]))
    return all(oks)


def test_full_network(orc, w):
    """END-TO-END: raw feats -> token_initializer -> diffusion_module -> dm_out.
    Exercises every learned weight and op from features to the per-step denoiser output
    (uses captured attn indices; create_attention_indices is verified separately)."""
    feats = {k[len("feats/"):]: orc[k] for k in orc if k.startswith("feats/")}
    Xn = a(orc["Xn"]); t = a(orc["t"])
    ti = TokenInitializer(w, "token_initializer", n_pairformer=2, n_head=16)
    init_out = ti(feats)
    attn_idx = a(orc["blocks/encoder/in_kwargs/indices"]); dt_idx = a(orc["dt_indices"])
    dm = R.DiffusionModule(w, sigma_data=16, n_recycle=2, n_head_atom=4)
    out = dm(Xn, t, feats, init_out, attn_idx, dt_idx)
    mx.eval(out["X_L"], out["sequence_logits_I"], out["sequence_indices_I"])
    ok1 = report("full.X_L (coords)", out["X_L"], orc["dm_out/X_L"])
    ok2 = report("full.sequence_logits", out["sequence_logits_I"], orc["dm_out/sequence_logits_I"])
    mi = np.asarray(out["sequence_indices_I"]); ri = np.asarray(orc["dm_out/sequence_indices_I"])
    agree = float((mi == ri).mean()); ok3 = agree == 1.0
    print(f"  [{'PASS' if ok3 else 'FAIL'}] {'full.sequence_indices':28s} top1={agree*100:.1f}%")
    return ok1 and ok2 and ok3


def test_attn_indices(orc, w):
    """create_attention_indices (geometry) vs the captured atom-level attn indices.
    Compared as per-row neighbor SETS (ties in kNN can reorder within a row)."""
    feats = {k[len("feats/"):]: orc[k] for k in orc if k.startswith("feats/")}
    got = create_attention_indices(feats, 128, 2, orc["Xn"])       # [1,700,128]
    ref = np.asarray(orc["blocks/encoder/in_kwargs/indices"])
    L = ref.shape[1]
    exact = bool((got == ref).all())
    ndiff = sum(1 for i in range(L) if set(got[0, i]) != set(ref[0, i]))
    ok = ndiff == 0
    print(f"  [{'PASS' if ok else 'FAIL'}] {'attn_indices (set match)':28s} "
          f"exact_elementwise={exact} rows_diff={ndiff}/{L}")
    return ok


BLOCKS = {
    "token_initializer": test_token_initializer,
    "attn_indices": test_attn_indices,
    "full_network": test_full_network,
    "sequence_head": test_sequence_head,
    "diffusion_transformer": test_diffusion_transformer,
    "encoder": test_encoder,
    "diffusion_token_encoder": test_diffusion_token_encoder,
    "decoder": test_decoder,
    "diffusion_module": test_diffusion_module,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", default="all")
    args = ap.parse_args()
    orc = load_oracle()
    w = load_weights()
    print(f"oracle arrays: {len(orc)} | weight tensors: {len(w)}")
    names = list(BLOCKS) if args.block == "all" else [args.block]
    allok = True
    for n in names:
        print(f"\n== {n} ==")
        allok &= bool(BLOCKS[n](orc, w))
    print("\nRESULT:", "ALL PASS ✓" if allok else "FAILURES ✗")


if __name__ == "__main__":
    main()
