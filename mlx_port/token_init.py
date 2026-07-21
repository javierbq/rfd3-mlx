"""
Token initializer (encoders.TokenInitializer) — one-time input embedding.
feats -> {Q_L_init, C_L, P_LL, S_I, Z_II}  (== the diffusion module's init_out).

Separate module (imports the shared ops/blocks from rfd3_mlx). Validated against
the captured init_out in parity.py.
"""
from __future__ import annotations

import mlx.core as mx
import numpy as np

from rfd3_mlx import (Downcast, PairformerBlock, Transition, atom_token_layout,
                      linear, relu, rms_norm)


class OneDFeatureEmbedder:
    """blocks.OneDFeatureEmbedder: sum of per-feature EmbeddingLayer (Linear no-bias)."""

    def __init__(self, w, prefix):
        pre = f"{prefix}.embedders."
        self.emb = {k[len(pre):-len(".weight")]: w[k]
                    for k in w if k.startswith(pre) and k.endswith(".weight")}

    def __call__(self, fx, L):
        out = None
        for f, W in self.emb.items():
            e = linear(fx[f].reshape(L, -1), W)             # collapse(x, L) then Linear
            out = e if out is None else out + e
        return out


class SinusoidalDistEmbed:
    """blocks.SinusoidalDistEmbed (n_freqs=32)."""

    def __init__(self, w, p, n_freqs=32):
        self.nf = n_freqs
        self.proj = w[f"{p}.output_proj.weight"]
        self.pvm = w[f"{p}.process_valid_mask.weight"]

    def __call__(self, pos, vmask):
        D = pos[..., :, None, :] - pos[..., None, :, :]
        dist = mx.sqrt(mx.sum(D * D, axis=-1))
        freq = mx.exp(-mx.log(mx.array(10000.0)) * mx.arange(self.nf).astype(mx.float32) / self.nf)
        ang = dist[..., None] * freq
        sc = mx.concatenate([mx.sin(ang), mx.cos(ang)], axis=-1)
        P = linear(sc, self.proj) * vmask
        P = P + linear(vmask.astype(mx.float32), self.pvm) * vmask
        return P


class PositionPairDistEmbedder:
    """blocks.PositionPairDistEmbedder (embed_frame=False; no process_d in the checkpoint)."""

    def __init__(self, w, p):
        self.pid = w[f"{p}.process_inverse_dist.weight"]
        self.pvm = w[f"{p}.process_valid_mask.weight"]

    def __call__(self, ref_pos, vmask):
        D = ref_pos[..., :, None, :] - ref_pos[..., None, :, :]
        norm = mx.clip(mx.sum(D * D, axis=-1, keepdims=True), 1e-6, None)
        inv = 1.0 / (1.0 + norm)
        vm = vmask.astype(mx.float32)
        P = linear(inv, self.pid) * vm
        P = P + linear(vm, self.pvm) * vm
        return P


class RelPosEncoding:
    """blocks.RelativePositionEncodingWithIndexRemoval (r_max=32, s_max=2). Index math in numpy."""

    def __init__(self, w, p, r_max=32, s_max=2):
        self.lin = w[f"{p}.linear.weight"]
        self.r_max, self.s_max = r_max, s_max
        self.ntp = 2 * r_max + 2 + 1

    def __call__(self, feats):
        r, s = self.r_max, self.s_max
        asym = np.asarray(feats["asym_id"]); ent = np.asarray(feats["entity_id"])
        res = np.asarray(feats["residue_index"]).astype(np.int64)
        tok = np.asarray(feats["token_index"]).astype(np.int64)
        sym = np.asarray(feats["sym_id"]).astype(np.int64)
        upm = np.asarray(feats["unindexing_pair_mask"])
        samechain = asym[:, None] == asym[None, :]
        same_ent = ent[:, None] == ent[None, :]
        d_res = np.where(samechain, np.clip(res[:, None] - res[None, :] + r, 0, 2 * r), 2 * r + 1)
        sameres = res[:, None] == res[None, :]
        d_tok = np.where(samechain & sameres, np.clip(tok[:, None] - tok[None, :] + r, 0, 2 * r), 2 * r + 1)
        d_chain = np.where(same_ent, np.clip(sym[:, None] - sym[None, :] + s, 0, 2 * s), 2 * s + 1)
        d_tok[upm] = self.ntp - 1
        d_res[upm] = self.ntp - 1
        A_relpos = np.eye(self.ntp)[d_res]
        A_reltok = np.eye(self.ntp)[d_tok]
        A_relchain = np.eye(2 * s + 2)[d_chain]
        cat = np.concatenate(
            [A_relpos, A_reltok, same_ent[..., None].astype(np.float64), A_relchain], axis=-1)
        return linear(mx.array(cat.astype("float32")), self.lin)


def pairwise_token_mean(P, lay):
    """block_utils.pairwise_mean_pool: [L,L,c] -> [I,I,c], sum over atom pairs within a
    token pair / (count_i * count_j). Gather rows then columns into the padded grid
    (masking padding), matching the einsum/one-hot reference for ragged atom counts."""
    L, _, c = P.shape
    I, A = lay["I"], lay["A"]
    vf = lay["valid_flat"]; gi = lay["gather_idx"]; cnt = lay["counts"]
    Prow = mx.take(P, gi, axis=0) * vf[:, None, None]              # [I*A, L, c]
    Prow = Prow.reshape(I, A, L, c).sum(axis=1) / cnt[:, None, None]   # [I, L, c]
    Pcol = mx.take(Prow, gi, axis=1) * vf[None, :, None]           # [I, I*A, c]
    Pcol = Pcol.reshape(I, I, A, c).sum(axis=2) / cnt[None, :, None]   # [I, I, c]
    return Pcol


class TokenInitializer:
    """encoders.TokenInitializer. feats -> init_out."""

    def __init__(self, w, p="token_initializer", n_pairformer=2, n_head=16):
        self.emb_tok = OneDFeatureEmbedder(w, f"{p}.token_1d_embedder")
        self.emb_a1 = OneDFeatureEmbedder(w, f"{p}.atom_1d_embedder_1")
        self.emb_a2 = OneDFeatureEmbedder(w, f"{p}.atom_1d_embedder_2")
        self.tpt = Transition(w, f"{p}.transition_post_token")
        self.tpa = Transition(w, f"{p}.transition_post_atom")
        self.downcast_atom = Downcast(w, f"{p}.downcast_atom")
        self.psi_ln = w[f"{p}.process_s_init.0.weight"]; self.psi_lin = w[f"{p}.process_s_init.1.weight"]
        self.zi = w[f"{p}.to_z_init_i.weight"]; self.zj = w[f"{p}.to_z_init_j.weight"]
        self.rpe = RelPosEncoding(w, f"{p}.relative_position_encoding")
        self.rpe2 = RelPosEncoding(w, f"{p}.relative_position_encoding2")
        self.ptb = w[f"{p}.process_token_bonds.weight"]
        self.rpe_tok = PositionPairDistEmbedder(w, f"{p}.ref_pos_embedder_tok")
        self.pf = [PairformerBlock(w, f"{p}.transformer_stack.{i}", n_head) for i in range(n_pairformer)]
        self.pzi_ln = w[f"{p}.process_z_init.0.weight"]; self.pzi_lin = w[f"{p}.process_z_init.1.weight"]
        self.tr1 = [Transition(w, f"{p}.transition_1.{i}") for i in range(2)]
        self.pst_ln = w[f"{p}.process_s_trunk.0.weight"]; self.pst_lin = w[f"{p}.process_s_trunk.1.weight"]
        self.motif = SinusoidalDistEmbed(w, f"{p}.motif_pos_embedder")
        self.refpos = PositionPairDistEmbedder(w, f"{p}.ref_pos_embedder")
        self.psl = w[f"{p}.process_single_l.1.weight"]; self.psm = w[f"{p}.process_single_m.1.weight"]
        self.pz_ln = w[f"{p}.process_z.0.weight"]; self.pz_lin = w[f"{p}.process_z.1.weight"]
        self.pair_mlp = [w[f"{p}.pair_mlp.{i}.weight"] for i in (1, 3, 5)]
        self.process_pll = w[f"{p}.process_pll.weight"]; self.project_pll = w[f"{p}.project_pll.weight"]

    def __call__(self, feats):
        tok_idx_np = np.asarray(feats["atom_to_token_map"]).astype(np.int64)
        L = tok_idx_np.shape[0]; I = int(tok_idx_np.max()) + 1
        is_ca = np.asarray(feats["is_ca"]); ca = mx.array(np.where(is_ca)[0])
        tok_idx = mx.array(tok_idx_np)
        lay = atom_token_layout(tok_idx_np)      # ragged atom<->token grid (static)
        fx = {name: mx.array(np.asarray(feats[name]).astype("float32"))
              for name in set(self.emb_tok.emb) | set(self.emb_a1.emb) | set(self.emb_a2.emb)}

        # --- init_tokens ---
        S = self.emb_tok(fx, I)[None]
        S = S + self.tpt(S)
        atomf = self.emb_a1(fx, L)[None]
        S = self.downcast_atom(atomf, S, lay)
        S = S + self.tpa(S)
        S = linear(rms_norm(S, self.psi_ln), self.psi_lin)
        # blocks.TokenInitializer: Z[i,j] = to_z_init_i(S)[j] + to_z_init_j(S)[i]
        # (to_z_init_i.unsqueeze(-3) puts i on the j-axis; to_z_init_j on the i-axis).
        Z = linear(S, self.zi)[:, None, :, :] + linear(S, self.zj)[:, :, None, :]
        Z = Z + self.rpe(feats)[None]
        tb = mx.array(np.asarray(feats["token_bonds"]).astype("float32"))[None, :, :, None]
        Z = Z + linear(tb, self.ptb)
        uid_ca = mx.take(mx.array(np.asarray(feats["ref_space_uid"]).astype("float32")), ca, axis=0)
        vmask_tok = (uid_ca[:, None] == uid_ca[None, :])[..., None]
        refpos_ca = mx.take(mx.array(np.asarray(feats["ref_pos"]).astype("float32")), ca, axis=0)
        Z = Z + self.rpe_tok(refpos_ca, vmask_tok)[None]
        for blk in self.pf:
            S, Z = blk(S, Z)
        Z = mx.concatenate([Z, self.rpe2(feats)[None]], axis=-1)
        Z = linear(rms_norm(Z, self.pzi_ln), self.pzi_lin)
        for t in self.tr1:
            Z = Z + t(Z)

        # --- init_atoms ---
        Q_L_init = self.emb_a2(fx, L)
        pst = linear(rms_norm(S[0], self.pst_ln), self.pst_lin)
        C_L = Q_L_init + mx.take(pst, tok_idx, axis=0)
        rp = mx.array(np.asarray(feats["ref_pos"]).astype("float32"))
        mp = mx.array(np.asarray(feats["motif_pos"]).astype("float32"))
        mfix = np.asarray(feats["is_motif_atom_with_fixed_coord"])
        vmask_m = mx.array((mfix[:, None] & mfix[None, :]).astype("float32"))[..., None]
        P = self.motif(mp, vmask_m)
        uid = np.asarray(feats["ref_space_uid"]); same_tok = uid[:, None] == uid[None, :]
        seq = np.asarray(feats["is_motif_atom_with_fixed_seq"]); has_seq = seq[:, None] & seq[None, :]
        vmask_r = mx.array((same_tok & has_seq).astype("float32"))[..., None]
        P = P + self.refpos(rp, vmask_r)
        # process_single_l/m are Sequential(ReLU, Linear)
        P = P + (linear(relu(C_L), self.psl)[:, None, :] + linear(relu(C_L), self.psm)[None, :, :])
        Zc = linear(rms_norm(Z[0], self.pz_ln), self.pz_lin)
        P = P + mx.take(mx.take(Zc, tok_idx, axis=0), tok_idx, axis=1)
        pm = P
        for W in self.pair_mlp:
            pm = linear(relu(pm), W)
        P = P + pm
        pooled = pairwise_token_mean(linear(P, self.process_pll), lay)
        Z = Z + linear(pooled, self.project_pll)[None]
        return {"Q_L_init": Q_L_init, "C_L": C_L, "P_LL": P, "S_I": S[0], "Z_II": Z[0]}
