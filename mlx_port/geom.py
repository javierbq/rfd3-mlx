"""
create_attention_indices (block_utils) — coordinate-based sparse-attention neighbor
selection. Pure geometry (no weights); implemented in numpy for exact integer ops.
Verified against the captured atom-level attn indices in parity.py.
"""
import numpy as np


def build_index_mask(tok_idx, n_seq_neighbours, k_max, chain_id=None, base_mask=None):
    L = tok_idx.shape[0]
    k_max = min(k_max, L)
    I = int(tok_idx.max()) + 1
    n_atoms_per_token = np.bincount(tok_idx, minlength=I).astype(np.float64)
    tok = np.arange(I)
    token_diff = np.abs(tok[:, None] - tok[None, :])
    atom = np.arange(L)
    atom_diff = np.abs(atom[:, None] - atom[None, :])
    token_mask = token_diff <= n_seq_neighbours                    # [I,I]
    mask = token_mask[tok_idx[:, None], tok_idx[None, :]]          # [L,L]
    mask = mask & (atom_diff <= (k_max // 2))
    # exclude partially-included tokens
    n_query_per_token = np.zeros((L, I))
    np.add.at(n_query_per_token, (np.arange(L)[:, None], tok_idx[None, :]), mask.astype(np.float64))
    fully_included = n_query_per_token == n_atoms_per_token[None, :]   # [L,I]
    n_atoms_fi = np.zeros((I, I))
    np.add.at(n_atoms_fi, tok_idx, fully_included.astype(np.float64))
    full_token_mask = n_atoms_fi == n_atoms_per_token[:, None]        # [I,I]
    full_token_mask = full_token_mask[tok_idx[:, None], tok_idx[None, :]]
    mask = mask & full_token_mask
    # restrict sequence-local neighbours to the same chain (binder vs target)
    if chain_id is not None:
        mask = mask & (chain_id[:, None] == chain_id[None, :])
    if base_mask is not None:
        mask = mask & base_mask
    return mask


def _ksmallest_vals(A, k):
    """k smallest values per row, ascending. argpartition top-k instead of full sort
    (O(L·k) vs O(L² log L)); identical result — line 58 re-sorts, attention is
    permutation-invariant over keys, so only the selected set matters."""
    part = np.partition(A, k - 1, axis=1)[:, :k]
    return np.sort(part, axis=1)


def _ksmallest_args(A, k):
    """indices of the k smallest values per row, ordered by value ascending."""
    part = np.argpartition(A, k - 1, axis=1)[:, :k]
    row = np.arange(A.shape[0])[:, None]
    order = np.argsort(A[row, part], axis=1, kind="stable")
    return part[row, order]


def extend_index_mask_with_neighbours(mask, D_LL, k):
    L = D_LL.shape[0]
    k = min(k, L)
    inf = np.inf
    all_idx_row = np.broadcast_to(np.arange(L)[None, :], (L, L))
    idxs = _ksmallest_vals(np.where(mask, all_idx_row, inf), k)   # forced first (index-valued)
    Dm = np.where(mask, inf, D_LL)
    filler = _ksmallest_args(Dm, k)[:, ::-1]                       # k nearest (excl. masked), best last
    to_fill = idxs == inf
    idxs = np.where(to_fill, filler, idxs)
    return idxs.astype(np.int64)


def get_sparse_attention_indices(tok_idx, D_LL, n_seq_neighbours, k_max,
                                 chain_id=None, base_mask=None):
    mask = build_index_mask(tok_idx, n_seq_neighbours, k_max, chain_id=chain_id,
                            base_mask=base_mask)
    idxs = extend_index_mask_with_neighbours(mask, D_LL, k_max)
    idxs = np.sort(idxs, axis=-1)
    return idxs


def create_attention_indices(feats, n_attn_keys, n_attn_seq_neighbours, X_L, tok_idx=None):
    """Returns [1, L, k] int neighbor indices. Regular (<=3 chain) path; adds the
    same-chain restriction (block_utils.build_index_mask) so cross-chain pairs are
    only added as k-NN fillers, not as forced sequence neighbours."""
    tok_idx = np.asarray(feats["atom_to_token_map"] if tok_idx is None else tok_idx).astype(np.int64)
    X = np.asarray(X_L).astype(np.float64)
    if X.ndim == 2:
        X = X[None]                                               # [1,L,3]
    Dn = X.shape[0]
    L = tok_idx.shape[0]
    upm = np.asarray(feats["unindexing_pair_mask"])
    base_mask = ~upm[tok_idx[:, None], tok_idx[None, :]]           # [L,L] (upm symmetric)
    chain_id = np.asarray(feats["asym_id"])[tok_idx] if "asym_id" in feats else None
    k_actual = min(n_attn_keys, L)
    # One neighbour set per trajectory (coords differ across the batch). Dn=1 -> [1,L,k].
    outs = []
    for d in range(Dn):
        Dm = np.linalg.norm(X[d][:, None, :] - X[d][None, :, :], axis=-1)   # [L,L]
        outs.append(get_sparse_attention_indices(tok_idx, Dm, n_attn_seq_neighbours, k_actual,
                                                 chain_id=chain_id, base_mask=base_mask))
    return np.stack(outs, axis=0)                                 # [Dn,L,k]


def create_attention_indices_mlx(feats, n_attn_keys, n_attn_seq_neighbours, X_L, tok_idx=None):
    """GPU (MLX) port of create_attention_indices — mirrors the verified Swift createAttentionIndices,
    vectorised over the trajectory batch. Moves the per-step distance + top-k off the CPU/NumPy hot
    path onto the GPU. Returns int32 [D,L,k]. Equivalent to the numpy version (float32 vs float64
    distances can flip at most a handful of k-boundary ties; attention is permutation-invariant)."""
    import mlx.core as mx
    X = X_L if isinstance(X_L, mx.array) else mx.array(np.asarray(X_L, dtype=np.float32))
    if X.ndim == 2:
        X = X[None]                                               # [D,L,3]
    Dn, L = X.shape[0], X.shape[1]
    tok = mx.array(np.asarray(feats["atom_to_token_map"] if tok_idx is None else tok_idx).astype(np.int32))
    I = int(np.asarray(feats["asym_id"]).shape[0])
    asym = mx.array(np.asarray(feats["asym_id"]).astype(np.int32))
    upm = mx.array(np.asarray(feats["unindexing_pair_mask"]).astype(np.int32))
    k = min(n_attn_keys, L)
    BIG = mx.array(1e30, dtype=mx.float32)

    def gpairs(m):                                                # [I,I] -> [L,L]
        return mx.take(mx.take(m, tok, axis=0), tok, axis=1)

    onehot = (tok[:, None] == mx.arange(I)).astype(mx.float32)    # [L,I]
    napt = mx.sum(onehot, axis=0)                                 # [I]
    tar = mx.arange(I)
    tmask = (mx.abs(tar[:, None] - tar[None, :]) <= n_attn_seq_neighbours).astype(mx.int32)
    aar = mx.arange(L)
    mask = gpairs(tmask) * (mx.abs(aar[:, None] - aar[None, :]) <= (k // 2)).astype(mx.int32)
    fully = (mx.matmul(mask.astype(mx.float32), onehot) == napt[None, :]).astype(mx.float32)
    full_tok = (mx.matmul(onehot.T, fully) == napt[:, None]).astype(mx.int32)
    mask = mask * gpairs(full_tok)
    asym_l = mx.take(asym, tok, axis=0)
    mask = mask * (asym_l[:, None] == asym_l[None, :]).astype(mx.int32)
    mask = mask * (gpairs(upm) == 0).astype(mx.int32)
    m = mask > 0                                                  # [L,L]

    all_idx = mx.broadcast_to(mx.arange(L).astype(mx.float32)[None, :], (L, L))
    idxF = mx.where(m, all_idx, BIG)                              # [L,L] forced (coord-independent)
    idxF = mx.sort(mx.partition(idxF, kth=k - 1, axis=1)[:, :k], axis=1)          # [L,k]
    toFill = (idxF == BIG)[None]                                  # [1,L,k]

    dist = mx.sqrt(mx.sum((X[:, :, None, :] - X[:, None, :, :]) ** 2, axis=-1))   # [D,L,L]
    D2 = mx.where(m[None], BIG, dist)
    part = mx.argpartition(D2, kth=k - 1, axis=-1)[..., :k]       # [D,L,k]
    order = mx.argsort(mx.take_along_axis(D2, part, axis=-1), axis=-1)
    filler = mx.flip(mx.take_along_axis(part, order, axis=-1).astype(mx.float32), axis=-1)  # best last
    combined = mx.where(toFill, filler, idxF[None])
    return mx.sort(combined, axis=-1).astype(mx.int32)            # [D,L,k]
