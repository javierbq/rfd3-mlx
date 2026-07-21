import MLX

struct FourierEmbedding {
    let w, b: MLXArray
    init(_ ws: Weights, _ p: String) { w = ws["\(p).w"]; b = ws["\(p).b"] }
    func callAsFunction(_ t: MLXArray) -> MLXArray {
        cos(2 * Float.pi * (t.expandedDimensions(axis: -1) * w + b))
    }
}

// RFD3_diffusion_module.RFD3DiffusionModule — per-step forward + n_recycle loop + self-cond.
// Given token_initializer outputs (init_out) and precomputed attention indices.
public struct DiffusionModule {
    let sigmaData: Float, nRecycle: Int
    let processR, torLn, torLin, paLin, pcLn, pcLin: MLXArray
    let fourier: [FourierEmbedding], pnLn: [MLXArray], pnLin: [MLXArray]
    let downcastC: Downcast, downcastQ: Downcast
    let encoder: LocalAtomTransformer, dtok: DiffusionTokenEncoder
    let dit: DiffusionTransformer, decoder: Decoder, seqHead: SequenceHead

    public init(_ w: Weights, sigmaData: Float = 16, nRecycle: Int = 2, nHeadAtom: Int = 4) {
        let p = "diffusion_module"
        self.sigmaData = sigmaData; self.nRecycle = nRecycle
        processR = w["\(p).process_r.weight"]
        torLn = w["\(p).to_r_update.0.weight"]; torLin = w["\(p).to_r_update.1.weight"]
        paLin = w["\(p).process_a.linear.weight"]
        pcLn = w["\(p).process_c.0.weight"]; pcLin = w["\(p).process_c.1.weight"]
        fourier = (0..<2).map { FourierEmbedding(w, "\(p).fourier_embedding.\($0)") }
        pnLn = (0..<2).map { w["\(p).process_n.\($0).0.weight"] }
        pnLin = (0..<2).map { w["\(p).process_n.\($0).1.weight"] }
        downcastC = Downcast(w, "\(p).downcast_c"); downcastQ = Downcast(w, "\(p).downcast_q")
        encoder = LocalAtomTransformer(w, "\(p).encoder", nBlocks: 3, nHead: nHeadAtom)
        dtok = DiffusionTokenEncoder(w, "\(p).diffusion_token_encoder", sigmaData: sigmaData)
        dit = DiffusionTransformer(w, "\(p).diffusion_transformer")
        decoder = Decoder(w, "\(p).decoder", nBlocks: 3, nHead: nHeadAtom)
        seqHead = SequenceHead(w, "\(p).sequence_head")
    }

    func scaleIn(_ X: MLXArray, _ t: MLXArray) -> MLXArray {
        let tt = t.ndim == X.ndim - 1 ? t.expandedDimensions(axis: -1) : t
        return X / sqrt(tt * tt + sigmaData * sigmaData)
    }
    func scaleOut(_ R: MLXArray, _ X: MLXArray, _ t: MLXArray) -> MLXArray {
        let tt = t.ndim == X.ndim - 1 ? t.expandedDimensions(axis: -1) : t
        let sd = sigmaData, sd2 = sigmaData * sigmaData
        return (sd2 / (sd2 + tt * tt)) * X + (sd * tt / sqrt(sd2 + tt * tt)) * R
    }
    func processTime(_ tx: MLXArray, _ i: Int) -> MLXArray {
        var c = fourier[i](0.25 * log(maximum(tx, MLXArray(Float(1e-20))) / sigmaData))
        c = linear(rmsNorm(c, pnLn[i]), pnLin[i])
        return c * (tx .> 0).asType(c.dtype).expandedDimensions(axis: -1)
    }

    /// init_out: [Q_L_init,C_L,P_LL,S_I,Z_II] (unbatched). Returns (X_L, seqLogits, seqIdx).
    /// Token-level DiT attention indices are regenerated per recycle from the current CA
    /// coords (X_noisy on recycle 0, self-cond prediction after); `lay` = ragged layout.
    public func callAsFunction(_ xn: MLXArray, _ t: MLXArray, feats: [String: MLXArray],
                               qLInit: MLXArray, cL0: MLXArray, pLL: MLXArray, sI0: MLXArray,
                               zII0: MLXArray, attnIdx: MLXArray, caIdx: MLXArray,
                               lay: AtomTokenLayout) -> (MLXArray, MLXArray, MLXArray) {
        let D = xn.dim(0)
        let I = sI0.dim(0)
        let Z = zII0.expandedDimensions(axis: 0)                         // [1,I,I,c]
        let tokArange = MLXArray(Int32(0)..<Int32(I))
        let maskL = 1 - feats["is_motif_atom_with_fixed_coord"]!.asType(.float32)
        let tL = t.expandedDimensions(axis: -1) * maskL.expandedDimensions(axis: 0)   // [D,L]
        let maskI = 1 - feats["is_motif_token_with_fully_fixed_coord"]!.asType(.float32)
        let tI = t.expandedDimensions(axis: -1) * maskI.expandedDimensions(axis: 0)   // [D,I]

        let rUniform = scaleIn(xn, t)
        let rNoisy = scaleIn(xn, tL)

        var aI = maskedTokenMean(linear(rNoisy, paLin), lay)             // [D,I,768]
        var sI = downcastC(cL0.expandedDimensions(axis: 0), sI0.expandedDimensions(axis: 0), lay)
        var qL = qLInit.expandedDimensions(axis: 0) + linear(rNoisy, processR)
        var cL = cL0.expandedDimensions(axis: 0) + processTime(tL, 0)
        sI = sI + processTime(tI, 1)
        cL = cL + linear(rmsNorm(cL, pcLn), pcLin)
        qL = encoder(qL, cL, pLL, attnIdx)
        aI = downcastQ(qL, aI, lay, sI)

        var dSelf: MLXArray? = nil
        var xSelf: MLXArray? = nil                                       // self-cond prev X_L
        var out = (xn, xn, MLXArray.zeros([D, I]))                       // placeholder (loop overwrites)
        for _ in 0..<nRecycle {
            let tokX = xSelf ?? xn                                       // [D,L,3] raw coords
            let tokenCA = take(tokX[0], caIdx, axis: 0)                  // [I,3]
            let dtIdx = createAttentionIndices(feats, nKeys: 128, nSeq: 32, X: tokenCA, tok: tokArange)
            let (sI2, zII2) = dtok(rUniform, sI, Z, caIdx, dSelf: dSelf)
            let aI2 = dit(aI, sI2, zII2, dtIdx)
            let (aI3, qL2) = decoder(aI2, sI2, qL, cL, pLL, attnIdx, lay)
            let rUpdate = linear(rmsNorm(qL2, torLn), torLin)
            let xOut = scaleOut(rUpdate, xn, tL)
            let (logits, idx) = seqHead(aI3)
            let rCA = take(xOut, caIdx, axis: 1)
            dSelf = bucketizeDistogram(rCA, sigmaData: 1, nBins: 65)      // self-cond: sigma=1
            xSelf = xOut
            out = (xOut, logits, idx)
        }
        return out
    }
}
