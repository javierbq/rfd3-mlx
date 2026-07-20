import MLX

// block_utils.bucketize_scaled_distogram — R:[...,N,3] -> [...,N,N,nBins] one-hot.
func bucketizeDistogram(_ R: MLXArray, sigmaData: Float, minDist: Float = 1, maxDist: Float = 30,
                        nBins: Int = 65) -> MLXArray {
    let d = R.expandedDimensions(axis: -2) - R.expandedDimensions(axis: -3)  // [...,N,N,3]
    let dist = sqrt(sum(d * d, axis: -1))                                    // [...,N,N]
    let bins = MLX.linspace(minDist / sigmaData, maxDist / sigmaData, count: nBins - 1)
    let idx = sum((bins .< dist.expandedDimensions(axis: -1)).asType(.int32), axis: -1)  // [...,N,N]
    let ar = MLXArray(Int32(0) ..< Int32(nBins))
    return (idx.expandedDimensions(axis: -1) .== ar).asType(.float32)
}

// pairformer_layers.AttentionPairBiasPairformerDeepspeed (no-triangle, softmax over j).
struct PairformerAttention {
    let H: Int
    let ln1, ln0, qw, qb, kw, kln, vw, vln, gw, bw, aw: MLXArray
    init(_ w: Weights, _ p: String, _ nHead: Int) {
        H = nHead
        ln1 = w["\(p).ln_1.weight"]; ln0 = w["\(p).ln_0.weight"]
        qw = w["\(p).to_q.weight"]; qb = w["\(p).to_q.bias"]
        kw = w["\(p).to_k.weight"]; kln = w["\(p).to_k.ln.weight"]
        vw = w["\(p).to_v.weight"]; vln = w["\(p).to_v.ln.weight"]
        gw = w["\(p).to_g.0.weight"]; bw = w["\(p).to_b.weight"]; aw = w["\(p).to_a.weight"]
    }
    func callAsFunction(_ S: MLXArray, _ Z: MLXArray) -> MLXArray {
        let (B, I, c) = (S.dim(0), S.dim(1), S.dim(2)); let d = c / H
        let A = rmsNorm(S, ln1)
        let Q = linear(A, qw, qb).reshaped([B, I, H, d])
        let K = rmsNorm(linear(A, kw), kln).reshaped([B, I, H, d])
        let V = rmsNorm(linear(A, vw), vln).reshaped([B, I, H, d])
        let G = sigmoid(linear(A, gw)).reshaped([B, I, H, d])
        let Bbias = linear(rmsNorm(Z, ln0), bw)                       // [B,I,I,H]
        let Qh = Q.transposed(0, 2, 1, 3) / Float(d).squareRoot()     // [B,H,I,d]
        let Kh = K.transposed(0, 2, 1, 3), Vh = V.transposed(0, 2, 1, 3)
        let Bh = Bbias.transposed(0, 3, 1, 2)                         // [B,H,I,J]
        var scores = matmul(Qh, Kh.swappedAxes(-1, -2)) + Bh
        scores = softmax(scores.asType(.float32), axis: -1).asType(S.dtype)
        var out = matmul(scores, Vh)                                  // [B,H,I,d]
        out = out * G.transposed(0, 2, 1, 3)
        return linear(mergeHeads(out), aw)
    }
}

struct PairformerBlock {
    let zTrans, sTrans: Transition, attn: PairformerAttention
    init(_ w: Weights, _ p: String, _ nHead: Int) {
        zTrans = Transition(w, "\(p).z_transition"); sTrans = Transition(w, "\(p).s_transition")
        attn = PairformerAttention(w, "\(p).attention_pair_bias", nHead)
    }
    func callAsFunction(_ S: MLXArray, _ Z: MLXArray) -> (MLXArray, MLXArray) {
        let Z1 = Z + zTrans(Z)
        var S1 = S + attn(S, Z1)
        S1 = S1 + sTrans(S1)
        return (S1, Z1)
    }
}

// encoders.DiffusionTokenEncoder (use_distogram, use_self, sinusoidal=false).
public struct DiffusionTokenEncoder {
    let sigmaData: Float, nBins = 65
    let tr1: [Transition], tr2: [Transition], pf: [PairformerBlock]
    let pzLn, pzLin: MLXArray
    public init(_ w: Weights, _ p: String = "diffusion_module.diffusion_token_encoder",
                sigmaData: Float = 16, nPairformer: Int = 2, nHead: Int = 16) {
        self.sigmaData = sigmaData
        tr1 = (0..<2).map { Transition(w, "\(p).transition_1.\($0)") }
        tr2 = (0..<2).map { Transition(w, "\(p).transition_2.\($0)") }
        pf = (0..<nPairformer).map { PairformerBlock(w, "\(p).pairformer_stack.\($0)", nHead) }
        pzLn = w["\(p).process_z.0.weight"]; pzLin = w["\(p).process_z.1.weight"]
    }
    /// caIdx: integer CA-atom indices; dSelf: self-conditioning distogram or nil.
    public func callAsFunction(_ rL: MLXArray, _ sInit: MLXArray, _ zInit: MLXArray,
                               _ caIdx: MLXArray, dSelf: MLXArray? = nil) -> (MLXArray, MLXArray) {
        var S = sInit
        for t in tr1 { S = S + t(S) }
        var Z = zInit.ndim == 3 ? zInit.expandedDimensions(axis: 0) : zInit   // [B,I,I,c]
        let (B, I) = (Z.dim(0), Z.dim(1))
        let rCA = take(rL, caIdx, axis: 1)                                    // [B,I,3]
        let dLL = bucketizeDistogram(rCA, sigmaData: sigmaData, nBins: nBins)
        let dS = dSelf ?? MLXArray.zeros([B, I, I, nBins])
        Z = concatenated([Z, dLL, dS], axis: -1)
        Z = linear(rmsNorm(Z, pzLn), pzLin)
        for t in tr2 { Z = Z + t(Z) }
        for blk in pf { (S, Z) = blk(S, Z) }
        return (S, Z)
    }
}

// integer CA-atom indices from an is_ca mask (0/1 int array), materialized host-side.
public func caIndices(_ isCA: MLXArray) -> MLXArray {
    let m = isCA.asArray(Int32.self)
    let idx = (0..<m.count).filter { m[$0] != 0 }.map { Int32($0) }
    return MLXArray(idx)
}
