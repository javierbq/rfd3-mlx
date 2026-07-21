import MLX

// block_utils.create_attention_indices — regular (<=3 chain) path with the same-chain
// restriction. `tok` is the per-position token id: atom_to_token_map for the atom level,
// arange(I) for the token level (pass tokenCA coords as X). Returns [1, L, k] int32.
public func createAttentionIndices(_ feats: [String: MLXArray], nKeys: Int, nSeq: Int,
                                   X: MLXArray, tok tokIn: MLXArray? = nil) -> MLXArray {
    let Xf = X.ndim == 3 ? X[0] : X                          // [L,3]
    let L = Xf.dim(0)
    let tok = (tokIn ?? feats["atom_to_token_map"]!).asType(.int32)   // [L]
    let I = feats["asym_id"]!.dim(0)                         // token count
    let k = min(nKeys, L)
    let BIG = MLXArray(Float(1e30))

    let dd = Xf.expandedDimensions(axis: 1) - Xf.expandedDimensions(axis: 0)   // [L,L,3]
    let D = sqrt(sum(dd * dd, axis: -1))                     // [L,L]

    func gatherTokPairs(_ m: MLXArray) -> MLXArray { take(take(m, tok, axis: 0), tok, axis: 1) }

    let onehot = (tok.expandedDimensions(axis: 1) .== MLXArray(Int32(0)..<Int32(I))).asType(.float32) // [L,I]
    let nAtomsPerTok = sum(onehot, axis: 0)                  // [I]

    let tokArange = MLXArray(Int32(0)..<Int32(I))
    let tokenDiff = abs(tokArange.expandedDimensions(axis: 1) - tokArange.expandedDimensions(axis: 0))
    let tokenMask = (tokenDiff .<= Int32(nSeq)).asType(.int32)                 // [I,I]
    let atomArange = MLXArray(Int32(0)..<Int32(L))
    let atomDiff = abs(atomArange.expandedDimensions(axis: 1) - atomArange.expandedDimensions(axis: 0))
    var mask = gatherTokPairs(tokenMask) * (atomDiff .<= Int32(k / 2)).asType(.int32)  // [L,L]

    // exclude partially-included tokens (scatter -> matmul)
    let nQueryPerTok = matmul(mask.asType(.float32), onehot)                   // [L,I]
    let fullyIncl = (nQueryPerTok .== nAtomsPerTok.expandedDimensions(axis: 0)).asType(.float32)
    let nAtomsFI = matmul(onehot.transposed(1, 0), fullyIncl)                  // [I,I]
    let fullTok = (nAtomsFI .== nAtomsPerTok.expandedDimensions(axis: 1)).asType(.int32)
    mask = mask * gatherTokPairs(fullTok)

    // restrict forced sequence-neighbours to the same chain (binder vs target)
    let asym = take(feats["asym_id"]!.asType(.int32), tok, axis: 0)            // [L] per-position chain
    let sameChain = (asym.expandedDimensions(axis: 1) .== asym.expandedDimensions(axis: 0)).asType(.int32)
    mask = mask * sameChain

    let baseMask = (gatherTokPairs(feats["unindexing_pair_mask"]!.asType(.int32)) .== 0).asType(.int32)
    mask = mask * baseMask
    let m = mask .> 0                                        // [L,L] bool

    // sequence-forced indices first (ascending), then fill with nearest neighbours
    let allIdx = broadcast(MLXArray(Int32(0)..<Int32(L)).asType(.float32).expandedDimensions(axis: 0),
                           to: [L, L])
    var idxF = which(m, allIdx, BIG)
    // k smallest values via argPartition top-k instead of a full O(L^2 log L) sort — the
    // selected set is identical and the result is re-sorted below, so order is irrelevant.
    // (Verified byte-identical to argsort in the Python port; permutation-invariant downstream.)
    idxF = sorted(take(partitioned(idxF, kth: k - 1, axis: 1),
                       MLXArray(Int32(0)..<Int32(k)), axis: 1), axis: 1)          // [L,k]

    let D2 = which(m, broadcast(BIG, to: [L, L]), D)
    let part = take(argPartition(D2, kth: k - 1, axis: -1),
                    MLXArray(Int32(0)..<Int32(k)), axis: 1)                        // [L,k] args of k nearest
    let order = argSort(takeAlong(D2, part, axis: 1), axis: 1)                     // sort the k by distance
    var filler = takeAlong(part, order, axis: 1).asType(.float32)                  // distance ascending
    filler = take(filler, MLXArray((0..<k).reversed().map { Int32($0) }), axis: 1)  // best last

    let toFill = idxF .== BIG
    let combined = which(toFill, filler, idxF)
    let result = sorted(combined, axis: -1).asType(.int32).expandedDimensions(axis: 0)  // [1,L,k]
    // Materialize to a fresh concrete array. The atom- and token-level index graphs both
    // use sort/argSort on the same coords; leaving them lazy makes two live graphs that
    // alias in mlx-swift and corrupt the gather. A CPU round-trip severs the lineage.
    return MLXArray(result.asArray(Int32.self), [1, L, k])
}
