import MLX

// Transcribed from mlx_port/rfd3_mlx.py: AdaLN, full pair-bias attention, conditioned
// transition, the shared TransformerBlock, and the 18-block DiffusionTransformer.

func splitHeads(_ x: MLXArray, _ H: Int) -> MLXArray {   // [D,L,c] -> [D,H,L,d]
    let (D, L, c) = (x.dim(0), x.dim(1), x.dim(2))
    return x.reshaped([D, L, H, c / H]).transposed(0, 2, 1, 3)
}

func mergeHeads(_ x: MLXArray) -> MLXArray {             // [D,H,L,d] -> [D,L,H*d]
    let (D, H, L, d) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
    return x.transposed(0, 2, 1, 3).reshaped([D, L, H * d])
}

struct AdaLN {
    let lnS: MLXArray, gainW: MLXArray, gainB: MLXArray, biasW: MLXArray
    init(_ w: Weights, _ p: String) {
        lnS = w["\(p).ln_s.weight"]; gainW = w["\(p).to_gain.0.weight"]
        gainB = w["\(p).to_gain.0.bias"]; biasW = w["\(p).to_bias.weight"]
    }
    func callAsFunction(_ ai: MLXArray, _ si: MLXArray) -> MLXArray {
        let a = rmsNorm(ai, nil)                         // elementwise_affine=false
        let s = rmsNorm(si, lnS)
        return sigmoid(linear(s, gainW, gainB)) * a + linear(s, biasW)
    }
}

func pairbiasAttentionFull(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, _ b: MLXArray,
                           _ H: Int, _ mask: MLXArray?, _ g: MLXArray) -> MLXArray {
    let d = q.dim(2) / H
    let qh = splitHeads(q, H), kh = splitHeads(k, H), vh = splitHeads(v, H)
    let bh = b.transposed(0, 3, 1, 2)                    // [D,H,L,L]
    var attn = matmul(qh, kh.swappedAxes(-1, -2)) / Float(d).squareRoot() + bh
    if let mask {
        let m = mask.expandedDimensions(axis: 1)         // [D,1,L,L]
        attn = MLX.which(m, attn, MLXArray(Float(-1e30)))
    }
    attn = softmax(attn.asType(.float32), axis: -1).asType(q.dtype)
    var out = matmul(attn, vh)                           // [D,H,L,d]
    out = out * splitHeads(g, H)
    return mergeHeads(out)
}

// attention.sparse_pairbias_attention (full=false), gather K/V/bias by neighbor index.
// q,k,v,g: [D,L,c]; b: [L,L,H] (unbatched) or [D,L,L,H]; idx: [D,L,kk].
func sparsePairbiasAttention(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, _ b: MLXArray,
                             _ g: MLXArray, _ idx: MLXArray, _ H: Int) -> MLXArray {
    let D = q.dim(0), L = q.dim(1), c = q.dim(2), d = c / H
    var outs: [MLXArray] = []
    for dd in 0 ..< D {
        let qd = q[dd], kd = k[dd], vd = v[dd], gd = g[dd], id = idx[dd]   // [L,c], [L,kk]
        let kk = id.dim(1)
        let Bd = (b.ndim == 3) ? b : b[dd]                                 // [L,L,H]
        let Kg = take(kd, id, axis: 0).reshaped([L, kk, H, d]).transposed(0, 2, 1, 3) // [L,H,kk,d]
        let Vg = take(vd, id, axis: 0).reshaped([L, kk, H, d]).transposed(0, 2, 1, 3)
        let idxb = broadcast(id.expandedDimensions(axis: -1), to: [L, kk, H])
        let Bg = takeAlong(Bd, idxb, axis: 1).transposed(0, 2, 1)          // [L,H,kk]
        let Qh = qd.reshaped([L, H, d])
        var attn = sum(Qh.expandedDimensions(axis: 2) * Kg, axis: -1) / Float(d).squareRoot() // [L,H,kk]
        attn = attn + Bg
        attn = softmax(attn.asType(.float32), axis: -1).asType(q.dtype)
        var out = sum(attn.expandedDimensions(axis: -1) * Vg, axis: 2)     // [L,H,d]
        out = out * gd.reshaped([L, H, d])
        outs.append(out.reshaped([L, c]))
    }
    return stacked(outs, axis: 0)
}

struct AttentionPairBias {
    let H: Int, ada: AdaLN
    let qw, kw, vw, gw, bw, ow, lnQ, lnK, lopW, lopB: MLXArray
    init(_ w: Weights, _ p: String, _ nHead: Int) {
        H = nHead; ada = AdaLN(w, "\(p).ada_ln_1")
        qw = w["\(p).to_q.weight"]; kw = w["\(p).to_k.weight"]; vw = w["\(p).to_v.weight"]
        gw = w["\(p).to_g.0.weight"]; bw = w["\(p).to_b.weight"]; ow = w["\(p).to_o.weight"]
        lnQ = w["\(p).ln_q.weight"]; lnK = w["\(p).ln_k.weight"]
        lopW = w["\(p).linear_output_project.0.weight"]; lopB = w["\(p).linear_output_project.0.bias"]
    }
    func callAsFunction(_ Q: MLXArray, _ C: MLXArray, _ P: MLXArray, full: Bool,
                        mask: MLXArray? = nil, indices: MLXArray? = nil) -> MLXArray {
        let x = ada(Q, C)
        let q = rmsNorm(linear(x, qw), lnQ)
        let k = rmsNorm(linear(x, kw), lnK)
        let v = linear(x, vw)
        let g = sigmoid(linear(x, gw))
        let b = linear(P, bw)
        let ao = full ? pairbiasAttentionFull(q, k, v, b, H, mask, g)
                      : sparsePairbiasAttention(q, k, v, b, g, indices!, H)
        return sigmoid(linear(C, lopW, lopB)) * linear(ao, ow)
    }
}

struct ConditionedTransition {
    let ada: AdaLN, l1, l2, l3, lopW, lopB: MLXArray
    init(_ w: Weights, _ p: String) {
        ada = AdaLN(w, "\(p).ada_ln")
        l1 = w["\(p).linear_1.weight"]; l2 = w["\(p).linear_2.weight"]; l3 = w["\(p).linear_3.weight"]
        lopW = w["\(p).linear_output_project.0.weight"]; lopB = w["\(p).linear_output_project.0.bias"]
    }
    func callAsFunction(_ ai: MLXArray, _ si: MLXArray) -> MLXArray {
        let a = ada(ai, si)
        let Bi = silu(linear(a, l1)) * linear(a, l2)
        return sigmoid(linear(si, lopW, lopB)) * linear(Bi, l3)
    }
}

struct TransformerBlock {
    let attn: AttentionPairBias, trans: ConditionedTransition
    init(_ w: Weights, _ p: String, _ nHead: Int) {
        attn = AttentionPairBias(w, "\(p).attention_pair_bias", nHead)
        trans = ConditionedTransition(w, "\(p).transition_block")
    }
    func callAsFunction(_ Q: MLXArray, _ C: MLXArray, _ Z: MLXArray, full: Bool,
                        mask: MLXArray? = nil, indices: MLXArray? = nil) -> MLXArray {
        let Q1 = Q + attn(Q, C, Z, full: full, mask: mask, indices: indices)
        return Q1 + trans(Q1, C)
    }
}

// blocks.LocalAtomTransformer — n_blocks blocks, sparse gather attention over indices.
public struct LocalAtomTransformer {
    let blocks: [TransformerBlock]
    public init(_ w: Weights, _ p: String, nBlocks: Int, nHead: Int) {
        blocks = (0 ..< nBlocks).map { TransformerBlock(w, "\(p).blocks.\($0)", nHead) }
    }
    public func callAsFunction(_ Q: MLXArray, _ C: MLXArray, _ P: MLXArray,
                               _ indices: MLXArray) -> MLXArray {
        var q = Q
        for blk in blocks { q = blk(q, C, P, full: false, indices: indices) }
        return q
    }
}

func indicesToMask(_ idx: MLXArray, _ L: Int) -> MLXArray {   // [D,L,k] -> [D,L,L] bool
    let ar = MLXArray(Int32(0) ..< Int32(L)).reshaped([1, 1, 1, L])
    let oh = idx.expandedDimensions(axis: -1) .== ar          // [D,L,k,L]
    return oh.asType(.int32).max(axis: 2) .> 0
}

public struct DiffusionTransformer {
    let blocks: [TransformerBlock]
    public init(_ w: Weights, _ p: String = "diffusion_module.diffusion_transformer",
                nBlock: Int = 18, nHead: Int = 16) {
        blocks = (0 ..< nBlock).map { TransformerBlock(w, "\(p).blocks.\($0)", nHead) }
    }
    public func callAsFunction(_ aI: MLXArray, _ sI: MLXArray, _ zII: MLXArray,
                               _ indices: MLXArray) -> MLXArray {
        let mask = indicesToMask(indices, aI.dim(1))
        var A = aI
        for blk in blocks { A = blk(A, sI, zII, full: true, mask: mask) }
        return A
    }
}
