import MLX

// block_utils ragged atom<->token grid (build_valid_mask / ungroup_atoms / group_atoms).
// A real target has real per-residue atom counts, so tokens are RAGGED. Atoms are padded
// into an [I, A] grid (A = max atoms/token) with a validity mask; ungroup/group scatter &
// gather between the flat [L] atom list and that grid. (Uniform atom14 -> A==14 == reshape.)
public struct AtomTokenLayout {
    public let I: Int, A: Int
    public let flatPos: MLXArray      // [L]   atom -> padded-grid slot (tok*A + slot)
    public let gatherIdx: MLXArray    // [I*A] grid slot -> atom index (padding -> 0)
    public let validFlat: MLXArray    // [I*A] 1.0 where a real atom sits
    public let validIA: MLXArray      // [I,A] same mask, gridded
    public let counts: MLXArray       // [I]   atoms per token (float)

    public init(_ tokIdx: MLXArray) {
        let tok = tokIdx.asType(.int32).asArray(Int32.self)
        let L = tok.count
        let nTok = Int(tok.max() ?? -1) + 1
        var cnt = [Int32](repeating: 0, count: nTok)
        for a in 0..<L { cnt[Int(tok[a])] += 1 }
        let Amax = Int(cnt.max() ?? 0)
        var seen = [Int32](repeating: 0, count: nTok)
        var flat = [Int32](repeating: 0, count: L)
        var gather = [Int32](repeating: 0, count: nTok * Amax)
        var vflat = [Float](repeating: 0, count: nTok * Amax)
        for a in 0..<L {
            let t = Int(tok[a]); let s = Int(seen[t]); seen[t] += 1
            let pos = t * Amax + s
            flat[a] = Int32(pos); gather[pos] = Int32(a); vflat[pos] = 1.0
        }
        I = nTok; A = Amax
        flatPos = MLXArray(flat)
        gatherIdx = MLXArray(gather)
        validFlat = MLXArray(vflat)
        validIA = MLXArray(vflat).reshaped([nTok, Amax])
        counts = MLXArray(cnt.map { Float($0) })
    }
}

func ungroupAtoms(_ qL: MLXArray, _ lay: AtomTokenLayout) -> MLXArray {   // [B,L,c] -> [B,I,A,c]
    let (B, c) = (qL.dim(0), qL.dim(2))
    let G = take(qL, lay.gatherIdx, axis: 1) * lay.validFlat.reshaped([1, -1, 1])
    return G.reshaped([B, lay.I, lay.A, c])
}

func groupAtoms(_ qIA: MLXArray, _ lay: AtomTokenLayout) -> MLXArray {    // [B,I,A,c] -> [B,L,c]
    let (B, c) = (qIA.dim(0), qIA.dim(3))
    return take(qIA.reshaped([B, lay.I * lay.A, c]), lay.flatPos, axis: 1)
}

func maskedTokenMean(_ qL: MLXArray, _ lay: AtomTokenLayout) -> MLXArray {  // [B,L,c] -> [B,I,c]
    ungroupAtoms(qL, lay).sum(axis: 2) / lay.counts.reshaped([1, -1, 1])
}

// block_utils.pairwise_mean_pool: [L,L,c] -> [I,I,c], sum over atom pairs within a token
// pair / (count_i * count_j). Gather rows then columns into the padded grid (mask padding).
func pairwiseTokenMean(_ P: MLXArray, _ lay: AtomTokenLayout) -> MLXArray {
    let (c, Lc) = (P.dim(2), P.dim(1)); let (I, A) = (lay.I, lay.A)
    var Prow = take(P, lay.gatherIdx, axis: 0) * lay.validFlat.reshaped([-1, 1, 1])   // [I*A,L,c]
    Prow = Prow.reshaped([I, A, Lc, c]).sum(axis: 1) / lay.counts.reshaped([-1, 1, 1]) // [I,L,c]
    var Pcol = take(Prow, lay.gatherIdx, axis: 1) * lay.validFlat.reshaped([1, -1, 1]) // [I,I*A,c]
    Pcol = Pcol.reshaped([I, I, A, c]).sum(axis: 2) / lay.counts.reshaped([1, -1, 1])  // [I,I,c]
    return Pcol
}
