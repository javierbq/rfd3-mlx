import MLX

// block_utils.create_attention_indices — single-chain path. Returns [1, L, k] int32.
// Transcribed from geom.py; scatter-counts done as matmul with the atom->token one-hot.
public func createAttentionIndices(_ feats: [String: MLXArray], nKeys: Int, nSeq: Int,
                                   X: MLXArray) -> MLXArray {
    let Xf = X.ndim == 3 ? X[0] : X                         // [L,3]
    let L = Xf.dim(0)
    let tok = feats["atom_to_token_map"]!.asType(.int32)     // [L]
    let I = feats["restype"]!.dim(0)
    let k = min(nKeys, L)
    let BIG = MLXArray(Float(1e30))

    // pairwise CA-agnostic atom distances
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

    let baseMask = (gatherTokPairs(feats["unindexing_pair_mask"]!.asType(.int32)) .== 0).asType(.int32)
    mask = mask * baseMask
    let m = mask .> 0                                        // [L,L] bool

    // sequence-forced indices first (ascending), then fill with nearest neighbours
    let allIdx = broadcast(MLXArray(Int32(0)..<Int32(L)).asType(.float32).expandedDimensions(axis: 0),
                           to: [L, L])
    var idxF = which(m, allIdx, BIG)
    idxF = take(sorted(idxF, axis: 1), MLXArray(Int32(0)..<Int32(k)), axis: 1)   // [L,k]

    let D2 = which(m, broadcast(BIG, to: [L, L]), D)
    var filler = take(argSort(D2, axis: -1), MLXArray(Int32(0)..<Int32(k)), axis: 1).asType(.float32)
    filler = take(filler, MLXArray((0..<k).reversed().map { Int32($0) }), axis: 1)  // best last

    let toFill = idxF .== BIG
    let combined = which(toFill, filler, idxF)
    let result = sorted(combined, axis: -1).asType(.int32)
    return result.expandedDimensions(axis: 0)               // [1,L,k]
}
