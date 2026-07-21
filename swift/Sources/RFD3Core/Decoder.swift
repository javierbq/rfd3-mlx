import MLX

// attention.GatedCrossAttention — q:[B,T,nq,cq], kv:[B,T,nk,ckv] -> [B,T,nq,cq].
struct GatedCrossAttention {
    let H: Int, cm: Int, scale: Float
    let lnQ, lnKV, qw, kw, vw, gw, ow, ob, qn, kn: MLXArray
    init(_ w: Weights, _ p: String, _ nHead: Int, _ cModel: Int) {
        H = nHead; cm = cModel; scale = 1 / Float(cModel / nHead).squareRoot()
        lnQ = w["\(p).ln_q.weight"]; lnKV = w["\(p).ln_kv.weight"]
        qw = w["\(p).to_q.weight"]; kw = w["\(p).to_k.weight"]; vw = w["\(p).to_v.weight"]
        gw = w["\(p).to_g.0.weight"]; ow = w["\(p).to_out.0.weight"]; ob = w["\(p).to_out.0.bias"]
        qn = w["\(p).q_norm.weight"]; kn = w["\(p).k_norm.weight"]
    }
    func heads(_ x: MLXArray) -> MLXArray {                 // [B,T,n,cm] -> [B,H,T,n,c]
        let (B, T, n) = (x.dim(0), x.dim(1), x.dim(2)); let c = cm / H
        return x.reshaped([B, T, n, H, c]).transposed(0, 3, 1, 2, 4)
    }
    func callAsFunction(_ q0: MLXArray, _ kv0: MLXArray, kvValid: MLXArray? = nil) -> MLXArray {
        let q = rmsNorm(q0, lnQ), kv = rmsNorm(kv0, lnKV)
        let Qh = heads(rmsNorm(linear(q, qw), qn))
        let Kh = heads(rmsNorm(linear(kv, kw), kn))
        let Vh = heads(linear(kv, vw))
        let Gh = heads(sigmoid(linear(q, gw)))
        var attn = matmul(Qh, Kh.swappedAxes(-1, -2)) * scale   // [B,H,T,nq,nk]
        if let kvValid {                                       // mask padded key atoms
            let mk = kvValid.reshaped([1, 1, kvValid.dim(0), 1, kvValid.dim(1)])  // [1,1,T,1,nk]
            attn = MLX.which(mk .> 0, attn, MLXArray(Float(-1e30)))
        }
        attn = softmax(attn.asType(.float32), axis: -1).asType(q0.dtype)
        var out = matmul(attn, Vh) * Gh                        // [B,H,T,nq,c]
        let (B, H2, T, nq, c) = (out.dim(0), out.dim(1), out.dim(2), out.dim(3), out.dim(4))
        out = out.transposed(0, 2, 3, 1, 4).reshaped([B, T, nq, H2 * c])
        return linear(out, ow, ob)
    }
}

struct Upcast {
    let nSplit: Int, gca: GatedCrossAttention
    init(_ w: Weights, _ p: String, nSplit: Int = 3, nHead: Int = 4, cModel: Int = 128) {
        self.nSplit = nSplit; gca = GatedCrossAttention(w, "\(p).gca", nHead, cModel)
    }
    func callAsFunction(_ qL: MLXArray, _ aI: MLXArray, _ lay: AtomTokenLayout) -> MLXArray {
        let (B, T) = (qL.dim(0), aI.dim(1))
        let qIA = ungroupAtoms(qL, lay)                        // [B,I,A,c] padded
        let aSplit = aI.reshaped([B, T, nSplit, aI.dim(-1) / nSplit])
        // kv = A_split (not atoms) => no key mask; padded query rows dropped by group.
        return groupAtoms(qIA + gca(qIA, aSplit), lay)
    }
}

struct Downcast {
    let gca: GatedCrossAttention, psLn: MLXArray?, psLin: MLXArray?
    init(_ w: Weights, _ p: String, nHead: Int = 4, cModel: Int = 128) {
        gca = GatedCrossAttention(w, "\(p).gca", nHead, cModel)
        psLn = w.has("\(p).process_s.0.weight") ? w["\(p).process_s.0.weight"] : nil
        psLin = w.has("\(p).process_s.1.weight") ? w["\(p).process_s.1.weight"] : nil
    }
    func callAsFunction(_ qL: MLXArray, _ aI0: MLXArray, _ lay: AtomTokenLayout,
                        _ sI: MLXArray? = nil) -> MLXArray {
        let qIA = ungroupAtoms(qL, lay)                        // [B,I,A,c] padded
        // kv = atoms => mask padded keys so they don't pollute the token pooling.
        var aI = aI0 + gca(aI0.expandedDimensions(axis: 2), qIA, kvValid: lay.validIA).squeezed(axis: 2)
        if let psLin, let psLn, let sI { aI = aI + linear(rmsNorm(sI, psLn), psLin) }
        return aI
    }
}

// blocks.CompactStreamingDecoder — 3x (upcast -> sparse atom transformer) -> downcast.
public struct Decoder {
    let upcast: [Upcast], atom: [TransformerBlock], downcast: Downcast
    public init(_ w: Weights, _ p: String = "diffusion_module.decoder", nBlocks: Int = 3, nHead: Int = 4) {
        upcast = (0..<nBlocks).map { Upcast(w, "\(p).upcast.\($0)") }
        atom = (0..<nBlocks).map { TransformerBlock(w, "\(p).atom_transformer.\($0)", nHead) }
        downcast = Downcast(w, "\(p).downcast")
    }
    /// returns (A_I, Q_L)
    public func callAsFunction(_ aI: MLXArray, _ sI: MLXArray, _ qL0: MLXArray, _ cL: MLXArray,
                               _ pLL: MLXArray, _ indices: MLXArray,
                               _ lay: AtomTokenLayout) -> (MLXArray, MLXArray) {
        var qL = qL0
        for i in 0..<upcast.count {
            qL = upcast[i](qL, aI, lay)
            qL = atom[i](qL, cL, pLL, full: false, indices: indices)
        }
        return (downcast(qL, aI, lay, sI), qL)
    }
}
