"""
RFD3 in MLX — faithful reimplementation of the deployable RFD3 network.

Ported block-by-block from RosettaCommons/foundry@production models/rfd3, each
validated numerically against the PyTorch oracle fixture (see parity.py).

Weight layout note: PyTorch nn.Linear stores weight as [out, in] and computes
x @ W.T. We keep that layout and do the same, so exported weights load verbatim.

Status: PORT COMPLETE — full standalone generator, all learned parts validated vs the
PyTorch oracle on CPU fp32 (see parity.py; token_init.py, geom.py, sampler.py):
  ✓ SequenceHead                (rel 1e-7, 100% index agreement)
  ✓ LocalAtomTransformer/encoder (sparse gather attention; rel 1e-7)
  ✓ DiffusionTokenEncoder       (distogram + no-triangle pairformer; rel 3e-7)
  ✓ DiffusionTransformer        (18 blocks, 88% of params; rel 8e-6)
  ✓ Decoder                     (GatedCrossAttention up/down-cast; rel 6e-7)
  ✓ DiffusionModule (WHOLE per-step forward incl. 2x recycle + self-conditioning; rel 8e-6)
  ✓ TokenInitializer (token_init.py; init_out rel <=3e-7, Q_L_init exact)
  ✓ create_attention_indices (geom.py; EXACT vs captured indices)
  ✓ Full network feats->dm_out (coords rel 7e-6, seq 100%) + EDM sampler (sampler.py) that
    generates valid de novo backbones (CA-CA 3.82 A) from noise.
"""
from __future__ import annotations

import numpy as np

import mlx.core as mx

from geom import create_attention_indices
import os as _os

def _memdbg(tag, *arrs):
    """Guarded phase-wise peak-memory probe (RFD3_MEMDEBUG=1): eval, print active/peak, reset."""
    if not _os.environ.get("RFD3_MEMDEBUG"):
        return
    mx.eval(*arrs)
    print(f"    [mem] {tag:16s} active {mx.get_active_memory()/1e9:6.2f} GB  peak {mx.get_peak_memory()/1e9:6.2f} GB", flush=True)
    try: mx.reset_peak_memory()
    except Exception: pass


# ----------------------------------------------------------------------------
# Foundational ops (match rfd3.model.layers.layer_utils)
# ----------------------------------------------------------------------------
class QW:
    """A weight-only quantized Linear weight (MLX mx.quantize). Holds packed weight,
    per-group scales/biases. Consumed by linear() via mx.quantized_matmul."""
    __slots__ = ("wq", "scales", "biases", "bits", "gs", "shape")

    def __init__(self, wq, scales, biases, bits, gs, shape):
        self.wq, self.scales, self.biases = wq, scales, biases
        self.bits, self.gs, self.shape = bits, gs, shape

    def nbytes(self):
        return int(self.wq.nbytes + self.scales.nbytes + self.biases.nbytes)


def linear(x, w, b=None):
    """nn.Linear: weight [out, in], y = x @ w.T (+ b). Dispatches on fp32 array vs QW."""
    if isinstance(w, QW):
        s = x.shape
        x2 = x.reshape(-1, s[-1]) if x.ndim != 2 else x        # quantized_matmul: 2-D lhs
        y = mx.quantized_matmul(x2, w.wq, w.scales, w.biases,
                                transpose=True, group_size=w.gs, bits=w.bits)
        y = y.reshape(*s[:-1], -1) if x.ndim != 2 else y
    else:
        y = x.astype(w.dtype) @ w.T   # cast lhs to weight dtype so bf16 weights -> bf16 matmul
    if b is not None:
        y = y + b
    return y


# weight keys consumed via direct '@ .T' or otherwise unsafe to quantize are excluded;
# everything else with in_features % group_size == 0 is quantized (weight-only PTQ).
# coordinate/sequence-critical layers to keep in fp32 under mixed-precision quant:
# the adaLN-Zero gates + biases, per-layer output gate, pair-bias proj, the coordinate
# readout, and the sequence head. (Rationale: feasibility report + SimpleFold PTQ.)
SENSITIVE = ("to_r_update", "sequence_head", "linear_output_project",
             ".to_gain.", ".to_bias.", ".to_b.")


def quantize_weights(w, bits, group_size=64, keep_fp32=()):
    """Return a new weight dict with 2D Linear weights (in%gs==0) replaced by QW.
    Small / non-divisible weights, and any key containing a `keep_fp32` substring,
    stay fp32 (weight-only PTQ, like SimpleFold)."""
    if bits is None:
        return dict(w)
    out = {}
    n_q = n_fp = 0
    for k, v in w.items():
        sens = any(s in k for s in keep_fp32)
        quant = (not sens and v.ndim == 2 and v.shape[1] % group_size == 0
                 and v.shape[1] >= group_size and v.dtype == mx.float32)
        if quant:
            try:
                wq, scales, biases = mx.quantize(v, group_size=group_size, bits=bits)
                out[k] = QW(wq, scales, biases, bits, group_size, tuple(v.shape))
                n_q += 1
                continue
            except Exception:
                pass
        out[k] = v
        n_fp += 1
    out["__quant_meta__"] = {"bits": bits, "gs": group_size, "n_quant": n_q, "n_fp": n_fp}
    return out


def to_bf16(w, keep_fp32=SENSITIVE):
    """Cast 2D Linear weights to bfloat16 (2x less bandwidth; Apple GPUs run bf16 faster).
    Coordinate-critical layers (keep_fp32) and non-matmul params stay fp32; linear() casts
    the activation to the weight dtype, so matmuls run bf16 while elementwise stays fp32."""
    out = {}
    for k, v in w.items():
        if k == "__quant_meta__":
            out[k] = v; continue
        sens = any(s in k for s in keep_fp32)
        out[k] = v.astype(mx.bfloat16) if (not sens and isinstance(v, mx.array)
                                           and v.ndim == 2 and v.dtype == mx.float32) else v
    return out


def weight_bytes(w):
    tot = 0
    for k, v in w.items():
        if k == "__quant_meta__":
            continue
        tot += v.nbytes() if isinstance(v, QW) else int(v.nbytes)
    return tot


# torch nn.RMSNorm(eps=None) uses finfo(float32).eps
RMS_EPS = 1.1920928955078125e-07


def rms_norm(x, weight=None, eps=RMS_EPS):
    """nn.RMSNorm over the last dim. weight=None => elementwise_affine=False."""
    xf = x.astype(mx.float32)
    var = mx.mean(xf * xf, axis=-1, keepdims=True)
    xn = xf * mx.rsqrt(var + eps)
    if weight is not None:
        xn = xn * weight.astype(mx.float32)
    return xn.astype(x.dtype)


def relu(x):
    return mx.maximum(x, 0)


def silu(x):
    return x * mx.sigmoid(x)


# ----------------------------------------------------------------------------
# Blocks
# ----------------------------------------------------------------------------
class SequenceHead:
    """rfd3.model.layers.blocks.LinearSequenceHead.

    logits = Linear(768 -> 32)(A_I); indices = argmax(softmax(logits) * valid_mask).
    """

    def __init__(self, w: dict, prefix: str):
        self.lw = w[f"{prefix}.linear.weight"]      # [32, 768]
        self.lb = w[f"{prefix}.linear.bias"]        # [32]
        self.valid_mask = w[f"{prefix}.valid_out_mask"].astype(mx.float32)  # [32] bool->f32

    def __call__(self, A_I):
        logits = linear(A_I, self.lw, self.lb)              # [D, I, 32]
        probs = mx.softmax(logits.astype(mx.float32), axis=-1)
        probs = probs * self.valid_mask[None, None, :]
        probs = probs / (mx.sum(probs, axis=-1, keepdims=True) + 1e-8)
        indices = mx.argmax(probs, axis=-1)                 # [D, I]
        return logits, indices


# ----------------------------------------------------------------------------
# Diffusion transformer (LocalTokenTransformer) — 88% of the model
# ----------------------------------------------------------------------------
def sigmoid(x):
    return mx.sigmoid(x)


def split_heads(x, H):
    D, L, c = x.shape
    return mx.transpose(x.reshape(D, L, H, c // H), (0, 2, 1, 3))  # [D,H,L,d]


def merge_heads(x):
    D, H, L, d = x.shape
    return mx.transpose(x, (0, 2, 1, 3)).reshape(D, L, H * d)


class AdaLN:
    """layer_utils.AdaLN: ln_a (no affine) + ln_s (weight) -> gain*Ai + bias."""

    def __init__(self, w, p):
        self.ln_s_w = w[f"{p}.ln_s.weight"]
        self.gain_w = w[f"{p}.to_gain.0.weight"]
        self.gain_b = w[f"{p}.to_gain.0.bias"]
        self.bias_w = w[f"{p}.to_bias.weight"]

    def __call__(self, Ai, Si):
        Ai = rms_norm(Ai, None)                       # elementwise_affine=False
        Si = rms_norm(Si, self.ln_s_w)
        gain = sigmoid(linear(Si, self.gain_w, self.gain_b))
        return gain * Ai + linear(Si, self.bias_w)


def pairbias_attention_full(q, k, v, b, H, valid_mask, g):
    """attention.pairbias_attention_ (full/dense). b:[D,L,L,H], mask:[D,L,L] bool."""
    D, L, c = q.shape
    d = c // H
    qh = split_heads(q, H)                            # [D,H,L,d]
    kh = split_heads(k, H)
    vh = split_heads(v, H)
    bh = mx.transpose(b, (0, 3, 1, 2))                # [D,H,L,L]
    attn = (qh @ mx.swapaxes(kh, -1, -2)) / mx.sqrt(mx.array(float(d)))  # [D,H,L,L]
    attn = attn + bh
    if valid_mask is not None:
        neg = mx.array(-1e30, dtype=attn.dtype)
        m = valid_mask[:, None, :, :]                 # [D,1,L,L]
        attn = mx.where(m, attn, neg)
    attn = mx.softmax(attn.astype(mx.float32), axis=-1).astype(q.dtype)
    out = attn @ vh                                   # [D,H,L,d]
    out = out * split_heads(g, H)
    return merge_heads(out)                           # [D,L,c]


def _sparse_attn_single(q, k, v, g, B, idx, H):
    """One-batch sparse pair-bias attention. q,k,v,g:[L,c]; B:[L,L,H]; idx:[L,kk]."""
    L, c = q.shape
    kk = idx.shape[-1]
    d = c // H
    Kg = mx.take(k, idx, axis=0)                      # [L,kk,c]
    Vg = mx.take(v, idx, axis=0)
    idxb = mx.broadcast_to(idx[:, :, None], (L, kk, H))
    Bg = mx.take_along_axis(B, idxb, axis=1)          # [L,kk,H]
    Qh = q.reshape(L, H, d)
    Kg = mx.transpose(Kg.reshape(L, kk, H, d), (0, 2, 1, 3))   # [L,H,kk,d]
    Vg = mx.transpose(Vg.reshape(L, kk, H, d), (0, 2, 1, 3))
    Bg = mx.transpose(Bg, (0, 2, 1))                  # [L,H,kk]
    attn = mx.sum(Qh[:, :, None, :] * Kg, axis=-1) / mx.sqrt(mx.array(float(d)))
    attn = attn + Bg
    attn = mx.softmax(attn.astype(mx.float32), axis=-1).astype(q.dtype)   # over kk
    out = mx.sum(attn[:, :, :, None] * Vg, axis=2)    # [L,H,d]
    out = out * g.reshape(L, H, d)
    return out.reshape(L, c)


def sparse_pairbias_attention(q, k, v, b, g, idx, H):
    """attention.sparse_pairbias_attention (full=False). q,k,v,g:[D,L,c];
    b:[L,L,H] (unbatched) or [D,L,L,H]; idx:[D,L,kk]."""
    D = q.shape[0]
    outs = []
    for dd in range(D):
        Bd = b if b.ndim == 3 else b[dd]
        outs.append(_sparse_attn_single(q[dd], k[dd], v[dd], g[dd], Bd, idx[dd], H))
    return mx.stack(outs, axis=0)                     # [D,L,c]


class AttentionPairBias:
    """attention.LocalAttentionPairBias (conditioned on C_L). Supports full & sparse."""

    def __init__(self, w, p, n_head=16):
        self.H = n_head
        self.ada = AdaLN(w, f"{p}.ada_ln_1")
        self.qw = w[f"{p}.to_q.weight"]
        self.kw = w[f"{p}.to_k.weight"]
        self.vw = w[f"{p}.to_v.weight"]
        self.gw = w[f"{p}.to_g.0.weight"]
        self.bw = w[f"{p}.to_b.weight"]
        self.ow = w[f"{p}.to_o.weight"]
        self.ln_q = w[f"{p}.ln_q.weight"]
        self.ln_k = w[f"{p}.ln_k.weight"]
        self.lop_w = w[f"{p}.linear_output_project.0.weight"]
        self.lop_b = w[f"{p}.linear_output_project.0.bias"]

    def __call__(self, Q, C, P, *, full, mask=None, indices=None):
        x = self.ada(Q, C)
        q = rms_norm(linear(x, self.qw), self.ln_q)
        k = rms_norm(linear(x, self.kw), self.ln_k)
        v = linear(x, self.vw)
        g = sigmoid(linear(x, self.gw))
        b = linear(P, self.bw)                        # [...,H]
        if full:
            ao = pairbias_attention_full(q, k, v, b, self.H, mask, g)
        else:
            ao = sparse_pairbias_attention(q, k, v, b, g, indices, self.H)
        out = linear(ao, self.ow)
        out = sigmoid(linear(C, self.lop_w, self.lop_b)) * out
        return out


class ConditionedTransition:
    """blocks.ConditionedTransitionBlock (SwiGLU, adaLN-Zero gated)."""

    def __init__(self, w, p):
        self.ada = AdaLN(w, f"{p}.ada_ln")
        self.l1 = w[f"{p}.linear_1.weight"]
        self.l2 = w[f"{p}.linear_2.weight"]
        self.l3 = w[f"{p}.linear_3.weight"]
        self.lop_w = w[f"{p}.linear_output_project.0.weight"]
        self.lop_b = w[f"{p}.linear_output_project.0.bias"]

    def __call__(self, Ai, Si):
        a = self.ada(Ai, Si)
        Bi = silu(linear(a, self.l1)) * linear(a, self.l2)
        return sigmoid(linear(Si, self.lop_w, self.lop_b)) * linear(Bi, self.l3)


class TransformerBlock:
    """blocks.StructureLocalAtomTransformerBlock (attention + transition, residual).
    Shared by the token-level DiT (full attention) and atom-level encoder/decoder (sparse)."""

    def __init__(self, w, p, n_head):
        self.attn = AttentionPairBias(w, f"{p}.attention_pair_bias", n_head)
        self.trans = ConditionedTransition(w, f"{p}.transition_block")

    def __call__(self, Q, C, P, *, full, mask=None, indices=None):
        Q = Q + self.attn(Q, C, P, full=full, mask=mask, indices=indices)
        Q = Q + self.trans(Q, C)
        return Q


def indices_to_mask(idx, L):
    """block_utils.indices_to_mask -> [D,L,L] bool from [D,L,k] indices."""
    ar = mx.arange(L).reshape(1, 1, 1, L)
    oh = (idx[..., None] == ar)                       # [D,L,k,L]
    return mx.max(oh.astype(mx.int32), axis=2) > 0    # [D,L,L]


class DiffusionTransformer:
    """blocks.LocalTokenTransformer — n_block blocks, full attention over indices->mask."""

    def __init__(self, w, p, n_block=18, n_head=16):
        self.blocks = [TransformerBlock(w, f"{p}.blocks.{i}", n_head) for i in range(n_block)]

    def __call__(self, A_I, S_I, Z_II, indices):
        mask = indices_to_mask(indices, A_I.shape[1])
        for blk in self.blocks:
            A_I = blk(A_I, S_I, Z_II, full=True, mask=mask)
        return A_I


class LocalAtomTransformer:
    """blocks.LocalAtomTransformer — n_blocks blocks, sparse gather attention over indices."""

    def __init__(self, w, p, n_blocks=3, n_head=4):
        self.blocks = [TransformerBlock(w, f"{p}.blocks.{i}", n_head) for i in range(n_blocks)]

    def __call__(self, Q_L, C_L, P_LL, indices):
        for blk in self.blocks:
            Q_L = blk(Q_L, C_L, P_LL, full=False, indices=indices)
        return Q_L


# ----------------------------------------------------------------------------
# Diffusion token encoder (pooling + distogram + no-triangle pairformer)
# ----------------------------------------------------------------------------
class Transition:
    """layer_utils.Transition: RMSNorm -> SwiGLU (l1,l2 -> l3)."""

    def __init__(self, w, p):
        self.ln = w[f"{p}.layer_norm_1.weight"]
        self.l1 = w[f"{p}.linear_1.weight"]
        self.l2 = w[f"{p}.linear_2.weight"]
        self.l3 = w[f"{p}.linear_3.weight"]

    def __call__(self, x):
        x = rms_norm(x, self.ln)
        return linear(silu(linear(x, self.l1)) * linear(x, self.l2), self.l3)


def one_hot(idx, n):
    return (idx[..., None] == mx.arange(n)).astype(mx.float32)


def bucketize_distogram(R, sigma_data, min_dist=1.0, max_dist=30.0, n_bins=65):
    """block_utils.bucketize_scaled_distogram. R:[...,N,3] -> [...,N,N,n_bins] one-hot."""
    D = R[..., :, None, :] - R[..., None, :, :]        # [...,N,N,3]
    D = mx.sqrt(mx.sum(D * D, axis=-1))                # [...,N,N]
    mn, mxd = min_dist / sigma_data, max_dist / sigma_data
    bins = mx.linspace(mn, mxd, n_bins - 1)            # 64 edges
    # torch.bucketize(right=False): index = #edges strictly < D
    idx = mx.sum((bins < D[..., None]).astype(mx.int32), axis=-1)   # [...,N,N] in [0,64]
    return one_hot(idx, n_bins)


class PairformerAttention:
    """pairformer_layers.AttentionPairBiasPairformerDeepspeed (no-triangle, softmax over j)."""

    def __init__(self, w, p, n_head):
        self.H = n_head
        self.ln1 = w[f"{p}.ln_1.weight"]
        self.ln0 = w[f"{p}.ln_0.weight"]
        self.qw = w[f"{p}.to_q.weight"]
        self.qb = w[f"{p}.to_q.bias"]
        self.kw = w[f"{p}.to_k.weight"]
        self.kln = w[f"{p}.to_k.ln.weight"]
        self.vw = w[f"{p}.to_v.weight"]
        self.vln = w[f"{p}.to_v.ln.weight"]
        self.gw = w[f"{p}.to_g.0.weight"]
        self.bw = w[f"{p}.to_b.weight"]
        self.aw = w[f"{p}.to_a.weight"]

    def __call__(self, S, Z):
        B, I, c = S.shape
        H, d = self.H, c // self.H
        A = rms_norm(S, self.ln1)
        Q = linear(A, self.qw, self.qb).reshape(B, I, H, d)
        K = rms_norm(linear(A, self.kw), self.kln).reshape(B, I, H, d)
        V = rms_norm(linear(A, self.vw), self.vln).reshape(B, I, H, d)
        G = sigmoid(linear(A, self.gw)).reshape(B, I, H, d)
        Bbias = linear(rms_norm(Z, self.ln0), self.bw)          # [B,I,I,H]
        Qh = mx.transpose(Q, (0, 2, 1, 3)) / mx.sqrt(mx.array(float(d)))  # [B,H,I,d]
        Kh = mx.transpose(K, (0, 2, 1, 3))
        Vh = mx.transpose(V, (0, 2, 1, 3))
        Bh = mx.transpose(Bbias, (0, 3, 1, 2))                  # [B,H,I,I]
        scores = Qh @ mx.swapaxes(Kh, -1, -2) + Bh              # [B,H,I,J]
        attn = mx.softmax(scores.astype(mx.float32), axis=-1).astype(S.dtype)  # over J
        out = attn @ Vh                                         # [B,H,I,d]
        out = out * mx.transpose(G, (0, 2, 1, 3))
        out = merge_heads(out)                                  # [B,I,c]
        return linear(out, self.aw)


class PairformerBlock:
    """pairformer_layers.PairformerBlock (no triangle): z_transition, attn, s_transition."""

    def __init__(self, w, p, n_head):
        self.z_trans = Transition(w, f"{p}.z_transition")
        self.s_trans = Transition(w, f"{p}.s_transition")
        self.attn = PairformerAttention(w, f"{p}.attention_pair_bias", n_head)

    def __call__(self, S, Z):
        Z = Z + self.z_trans(Z)
        S = S + self.attn(S, Z)
        S = S + self.s_trans(S)
        return S, Z


class DiffusionTokenEncoder:
    """encoders.DiffusionTokenEncoder (use_distogram=True, use_self=True, sinusoidal=False)."""

    def __init__(self, w, p, sigma_data=16, n_pairformer=2, n_head=16):
        self.sigma_data = sigma_data
        self.tr1 = [Transition(w, f"{p}.transition_1.{i}") for i in range(2)]
        self.tr2 = [Transition(w, f"{p}.transition_2.{i}") for i in range(2)]
        self.pz_ln = w[f"{p}.process_z.0.weight"]
        self.pz_lin = w[f"{p}.process_z.1.weight"]
        self.pf = [PairformerBlock(w, f"{p}.pairformer_stack.{i}", n_head)
                   for i in range(n_pairformer)]
        self.n_bins = 65

    def __call__(self, R_L, S_init_I, Z_init_II, is_ca, D_II_self=None):
        S = S_init_I
        for t in self.tr1:
            S = S + t(S)
        Z = Z_init_II if Z_init_II.ndim == 4 else Z_init_II[None]   # [1 or B, I, I, c_z] (shared init)
        ca = mx.array(np.where(np.asarray(is_ca))[0])
        Db = R_L.shape[0]                                           # trajectory batch
        I = Z.shape[1]
        R_ca = mx.take(R_L, ca, axis=1)                             # [Db,I,3]
        D_LL = bucketize_distogram(R_ca, self.sigma_data, n_bins=self.n_bins)  # [Db,I,I,65]
        if D_II_self is None:
            D_II_self = mx.zeros((Db, I, I, self.n_bins))
        if Z.shape[0] == 1 and Db > 1:                             # broadcast shared Z_init over batch
            Z = mx.broadcast_to(Z, (Db, I, I, Z.shape[-1]))
        Z = mx.concatenate([Z, D_LL, D_II_self], axis=-1)          # [Db,I,I,258]
        Z = linear(rms_norm(Z, self.pz_ln), self.pz_lin)           # -> c_z
        for t in self.tr2:
            Z = Z + t(Z)
        for blk in self.pf:
            S, Z = blk(S, Z)
        return S, Z


# ----------------------------------------------------------------------------
# Decoder (CompactStreamingDecoder): atom<->token cross-attention up/down-cast
# Atoms are RAGGED per token (a real target has real per-residue atom counts, a
# diffused residue has 14). block_utils groups atoms into a padded [I, A] grid with
# a validity mask (A = max atoms/token); ungroup/group scatter/gather between the
# flat [L] atom list and that padded grid. (For a uniform atom14 monomer A==14 and
# this reduces to a plain reshape, matching the earlier fast path.)
# ----------------------------------------------------------------------------
A_PER_TOK = 14


def atom_token_layout(tok_idx_np):
    """block_utils.build_valid_mask layout: ragged atoms <-> padded [I, A] grid.
    Returns MLX index arrays reused by ungroup/group/masked pooling (static per design)."""
    tok = np.asarray(tok_idx_np).astype(np.int64)
    L = tok.shape[0]
    I = int(tok.max()) + 1
    counts = np.bincount(tok, minlength=I)
    A = int(counts.max())
    # within-token slot for each atom (atoms are contiguous & ordered by token)
    slot = np.arange(L) - np.cumsum(np.concatenate([[0], counts[:-1]]))[tok]
    flat_pos = (tok * A + slot).astype(np.int64)          # [L] atom -> padded-grid slot
    gather_idx = np.zeros(I * A, dtype=np.int64)
    gather_idx[flat_pos] = np.arange(L)                    # grid slot -> atom (pad->0)
    valid_flat = np.zeros(I * A, dtype=np.float32)
    valid_flat[flat_pos] = 1.0
    return {"L": L, "I": I, "A": A,
            "flat_pos": mx.array(flat_pos),
            "gather_idx": mx.array(gather_idx),
            "valid_flat": mx.array(valid_flat),                       # [I*A]
            "valid_IA": mx.array(valid_flat.reshape(I, A)),           # [I,A]
            "counts": mx.array(counts.astype(np.float32))}            # [I]


def ungroup_atoms(Q_L, lay):
    """[B,L,c] -> [B,I,A,c] padded with zeros."""
    B, L, c = Q_L.shape
    G = mx.take(Q_L, lay["gather_idx"], axis=1) * lay["valid_flat"][None, :, None]
    return G.reshape(B, lay["I"], lay["A"], c)


def group_atoms(Q_IA, lay):
    """[B,I,A,c] -> [B,L,c] (real atoms only, order preserved)."""
    B, I, A, c = Q_IA.shape
    return mx.take(Q_IA.reshape(B, I * A, c), lay["flat_pos"], axis=1)


def masked_token_mean(Q_L, lay):
    """[B,L,c] -> [B,I,c]: mean over each token's real atoms."""
    return ungroup_atoms(Q_L, lay).sum(axis=2) / lay["counts"][None, :, None]


class GatedCrossAttention:
    """attention.GatedCrossAttention. q:[B,T,nq,cq], kv:[B,T,nk,ckv] -> [B,T,nq,cq]."""

    def __init__(self, w, p, n_head, c_model):
        self.H = n_head
        self.cm = c_model
        self.scale = 1.0 / (c_model // n_head) ** 0.5
        self.ln_q = w[f"{p}.ln_q.weight"]
        self.ln_kv = w[f"{p}.ln_kv.weight"]
        self.qw = w[f"{p}.to_q.weight"]
        self.kw = w[f"{p}.to_k.weight"]
        self.vw = w[f"{p}.to_v.weight"]
        self.gw = w[f"{p}.to_g.0.weight"]
        self.ow = w[f"{p}.to_out.0.weight"]
        self.ob = w[f"{p}.to_out.0.bias"]
        self.qn = w[f"{p}.q_norm.weight"]
        self.kn = w[f"{p}.k_norm.weight"]

    def _heads(self, x):     # [B,T,n,cm] -> [B,H,T,n,c]
        B, T, n, _ = x.shape
        c = self.cm // self.H
        return mx.transpose(x.reshape(B, T, n, self.H, c), (0, 3, 1, 2, 4))

    def __call__(self, q, kv, kv_valid=None):
        q = rms_norm(q, self.ln_q)
        kv = rms_norm(kv, self.ln_kv)
        Q = rms_norm(linear(q, self.qw), self.qn)
        K = rms_norm(linear(kv, self.kw), self.kn)
        V = linear(kv, self.vw)
        G = sigmoid(linear(q, self.gw))
        Qh, Kh, Vh, Gh = self._heads(Q), self._heads(K), self._heads(V), self._heads(G)
        attn = (Qh @ mx.swapaxes(Kh, -1, -2)) * self.scale     # [B,H,T,nq,nk]
        if kv_valid is not None:                               # mask padded key atoms
            m = kv_valid[None, None, :, None, :]               # [1,1,T,1,nk]
            attn = mx.where(m > 0, attn, mx.array(-1e30, dtype=attn.dtype))
        attn = mx.softmax(attn.astype(mx.float32), axis=-1).astype(q.dtype)
        out = attn @ Vh                                        # [B,H,T,nq,c]
        out = out * Gh
        B, H, T, nq, c = out.shape
        out = mx.transpose(out, (0, 2, 3, 1, 4)).reshape(B, T, nq, H * c)
        return linear(out, self.ow, self.ob)


class Upcast:
    """blocks.Upcast (cross_attention): broadcast token A_I into atom Q_L."""

    def __init__(self, w, p, n_split=3, n_head=4, c_model=128):
        self.n_split = n_split
        self.gca = GatedCrossAttention(w, f"{p}.gca", n_head, c_model)

    def __call__(self, Q_L, A_I, lay):
        B, Ln, c = Q_L.shape
        T = A_I.shape[1]
        Q_IA = ungroup_atoms(Q_L, lay)                         # [B,I,A,c] padded
        cs = A_I.shape[-1] // self.n_split
        A_split = A_I.reshape(B, T, self.n_split, cs)          # [B,T,s,c_token/s]
        # kv = A_split (not atoms) => no key mask; padded query rows dropped by group.
        Q_IA = Q_IA + self.gca(Q_IA, A_split)
        return group_atoms(Q_IA, lay)


class Downcast:
    """blocks.Downcast (cross_attention, optional process_s): pool atom Q_L into token A_I."""

    def __init__(self, w, p, n_head=4, c_model=128):
        self.gca = GatedCrossAttention(w, f"{p}.gca", n_head, c_model)
        self.ps_ln = w.get(f"{p}.process_s.0.weight")
        self.ps_lin = w.get(f"{p}.process_s.1.weight")

    def __call__(self, Q_L, A_I, lay, S_I=None):
        Q_IA = ungroup_atoms(Q_L, lay)                         # [B,I,A,c] padded
        # kv = atoms => mask padded keys so they don't pollute the token pooling.
        upd = self.gca(A_I[:, :, None, :], Q_IA, kv_valid=lay["valid_IA"])[:, :, 0, :]
        A_I = A_I + upd
        if self.ps_lin is not None:
            A_I = A_I + linear(rms_norm(S_I, self.ps_ln), self.ps_lin)
        return A_I


class Decoder:
    """blocks.CompactStreamingDecoder — 3x (upcast -> sparse atom transformer) -> downcast."""

    def __init__(self, w, p, n_blocks=3, n_head_atom=4):
        self.upcast = [Upcast(w, f"{p}.upcast.{i}") for i in range(n_blocks)]
        self.atom = [TransformerBlock(w, f"{p}.atom_transformer.{i}", n_head_atom)
                     for i in range(n_blocks)]
        self.downcast = Downcast(w, f"{p}.downcast")

    def __call__(self, A_I, S_I, Q_L, C_L, P_LL, indices, lay):
        for up, at in zip(self.upcast, self.atom):
            Q_L = up(Q_L, A_I, lay)
            Q_L = at(Q_L, C_L, P_LL, full=False, indices=indices)
        A_I = self.downcast(Q_L, A_I, lay, S_I)
        return A_I, Q_L


# ----------------------------------------------------------------------------
# Diffusion module glue (RFD3_diffusion_module): time embed, scaling, recycle
# ----------------------------------------------------------------------------
class FourierEmbedding:
    """foundry FourierEmbedding: cos(2*pi*(t*w + b))."""

    def __init__(self, w, p):
        self.w = w[f"{p}.w"]
        self.b = w[f"{p}.b"]

    def __call__(self, t):
        return mx.cos(2 * mx.pi * (t[..., None] * self.w + self.b))


def token_mean_pool(Q_L, n_tok):
    """scatter_mean over atoms -> tokens; atom14 uniform grouping == reshape-mean."""
    B, L, c = Q_L.shape
    return Q_L.reshape(B, n_tok, A_PER_TOK, c).mean(axis=2)


class DiffusionModule:
    """RFD3_diffusion_module.RFD3DiffusionModule forward (given token_initializer outputs).

    Verifies the whole per-step network incl. the n_recycle loop and self-conditioning.
    Attention indices are supplied (atom-level attn_indices computed once; the token-level
    DiT mask is full for this size) — create_attention_indices geometry is a separate port.
    """

    def __init__(self, w, sigma_data=16, n_recycle=2, n_head_atom=4):
        p = "diffusion_module"
        self.sigma_data = sigma_data
        self.n_recycle = n_recycle
        self.process_r = w[f"{p}.process_r.weight"]                 # [c_atom,3]
        self.tor_ln = w[f"{p}.to_r_update.0.weight"]
        self.tor_lin = w[f"{p}.to_r_update.1.weight"]               # [3,c_atom]
        self.pa_lin = w[f"{p}.process_a.linear.weight"]             # [c_token,3]
        self.pc_ln = w[f"{p}.process_c.0.weight"]
        self.pc_lin = w[f"{p}.process_c.1.weight"]
        self.fourier = [FourierEmbedding(w, f"{p}.fourier_embedding.{i}") for i in range(2)]
        self.pn_ln = [w[f"{p}.process_n.{i}.0.weight"] for i in range(2)]
        self.pn_lin = [w[f"{p}.process_n.{i}.1.weight"] for i in range(2)]
        self.downcast_c = Downcast(w, f"{p}.downcast_c")
        self.downcast_q = Downcast(w, f"{p}.downcast_q")
        self.encoder = LocalAtomTransformer(w, f"{p}.encoder", n_blocks=3, n_head=n_head_atom)
        self.dtok = DiffusionTokenEncoder(w, f"{p}.diffusion_token_encoder",
                                          sigma_data=sigma_data, n_pairformer=2, n_head=16)
        self.dit = DiffusionTransformer(w, f"{p}.diffusion_transformer", n_block=18, n_head=16)
        self.decoder = Decoder(w, f"{p}.decoder", n_blocks=3, n_head_atom=n_head_atom)
        self.seq_head = SequenceHead(w, f"{p}.sequence_head")

    def scale_in(self, X, t):
        while t.ndim < X.ndim:          # [D]->[D,1,1] or [D,L]->[D,L,1]; batch (D>1) robust
            t = t[..., None]
        return X / mx.sqrt(t ** 2 + self.sigma_data ** 2)

    def scale_out(self, R, X, t):
        while t.ndim < X.ndim:
            t = t[..., None]
        sd = self.sigma_data
        return (sd ** 2 / (sd ** 2 + t ** 2)) * X + (sd * t / (sd ** 2 + t ** 2) ** 0.5) * R

    def process_time(self, t_x, i):
        c = self.fourier[i](0.25 * mx.log(mx.clip(t_x, 1e-20, None) / self.sigma_data))
        c = linear(rms_norm(c, self.pn_ln[i]), self.pn_lin[i])
        return c * (t_x > 0).astype(c.dtype)[..., None]

    def __call__(self, Xn, t, feats, init_out, attn_indices, dt_indices=None):
        tok_idx = np.asarray(feats["atom_to_token_map"])
        is_ca = np.asarray(feats["is_ca"]).astype(bool)
        ca_np = np.where(is_ca)[0]
        ca = mx.array(ca_np)
        L = tok_idx.shape[0]
        I = int(tok_idx.max()) + 1
        D = Xn.shape[0]
        tok_arange = np.arange(I)
        lay = atom_token_layout(tok_idx)          # ragged atom<->token grid (static)

        def token_indices(X_raw):
            # LocalTokenTransformer: create_attention_indices on the per-token CA of the
            # current raw coords (X_noisy on recycle 0, self-cond prediction after).
            # n_keys=128, n_local_tokens=32 (dt config). Full for I<=128, sparse above.
            # Per-trajectory (batch): [D,I,3] -> [D,I,k] (each traj its own neighbours).
            tok_ca = np.asarray(X_raw)[:, ca_np, :]                 # [D,I,3]
            return mx.array(create_attention_indices(feats, 128, 32, tok_ca,
                                                     tok_idx=tok_arange))

        Q_L_init = mx.array(init_out["Q_L_init"])
        C_L0 = mx.array(init_out["C_L"])
        P_LL = mx.array(init_out["P_LL"])
        S_I0 = mx.array(init_out["S_I"])
        Z_II = mx.array(init_out["Z_II"])[None]                     # [1,I,I,c_z]

        # 1 - m (logical not); NOT ~m — bitwise-not on int32 gives -1/-2, poisoning t_L/t_I.
        maskL = mx.array(1.0 - np.asarray(feats["is_motif_atom_with_fixed_coord"]).astype("float32"))
        t_L = t[:, None] * maskL[None, :]                          # [D,L]
        maskI = mx.array(1.0 - np.asarray(feats["is_motif_token_with_fully_fixed_coord"]).astype("float32"))
        t_I = t[:, None] * maskI[None, :]                          # [D,I]

        R_L_uniform = self.scale_in(Xn, t)
        R_noisy_L = self.scale_in(Xn, t_L)

        A_I = linear(R_noisy_L, self.pa_lin)                        # [D,L,c_token]
        A_I = masked_token_mean(A_I, lay)                          # [D,I,c_token]
        S_I = self.downcast_c(C_L0[None], S_I0[None], lay)          # pool atom C_L -> token S_I
        Q_L = Q_L_init[None] + linear(R_noisy_L, self.process_r)
        C_L = C_L0[None] + self.process_time(t_L, 0)
        S_I = S_I + self.process_time(t_I, 1)
        C_L = C_L + linear(rms_norm(C_L, self.pc_ln), self.pc_lin)
        Q_L = self.encoder(Q_L, C_L, P_LL, attn_indices)
        A_I = self.downcast_q(Q_L, A_I, lay, S_I)
        _memdbg("encoder", Q_L, A_I)

        D_II_self, X_L_self = None, None
        out = {}
        for _ in range(self.n_recycle):
            dt_idx = token_indices(Xn if X_L_self is None else X_L_self)
            S_I2, Z_II2 = self.dtok(R_L_uniform, S_I, Z_II, is_ca, D_II_self=D_II_self)
            _memdbg("dtok", S_I2, Z_II2)
            A_I2 = self.dit(A_I, S_I2, Z_II2, dt_idx)
            _memdbg("dit", A_I2)
            A_I3, Q_L2 = self.decoder(A_I2, S_I2, Q_L, C_L, P_LL, attn_indices, lay)
            _memdbg("decoder", A_I3, Q_L2)
            R_update_L = linear(rms_norm(Q_L2, self.tor_ln), self.tor_lin)
            X_out_L = self.scale_out(R_update_L, Xn, t_L)
            logits, idx = self.seq_head(A_I3)
            R_ca = mx.take(X_out_L, ca, axis=1)
            D_II_self = bucketize_distogram(R_ca, sigma_data=1, n_bins=65)   # self-cond: sigma_data=1
            X_L_self = X_out_L
            out = {"X_L": X_out_L, "sequence_logits_I": logits, "sequence_indices_I": idx}
        return out
