import MLX

// blocks.OneDFeatureEmbedder — sum of per-feature Linear(no-bias) embeddings.
struct OneDFeatureEmbedder {
    let emb: [(String, MLXArray)]
    init(_ w: Weights, _ prefix: String) {
        let pre = "\(prefix).embedders."
        emb = w.arrays.keys.filter { $0.hasPrefix(pre) && $0.hasSuffix(".weight") }
            .sorted().map { (String($0.dropFirst(pre.count).dropLast(7)), w[$0]) }
    }
    func callAsFunction(_ fx: [String: MLXArray], _ L: Int) -> MLXArray {
        var out: MLXArray? = nil
        for (f, W) in emb {
            let e = linear(fx[f]!.reshaped([L, -1]), W)
            out = (out == nil) ? e : out! + e
        }
        return out!
    }
}

struct SinusoidalDistEmbed {
    let nf: Int, proj, pvm: MLXArray
    init(_ w: Weights, _ p: String, nFreqs: Int = 32) {
        nf = nFreqs; proj = w["\(p).output_proj.weight"]; pvm = w["\(p).process_valid_mask.weight"]
    }
    func callAsFunction(_ pos: MLXArray, _ vmask: MLXArray) -> MLXArray {
        let d = pos.expandedDimensions(axis: -2) - pos.expandedDimensions(axis: -3)
        let dist = sqrt(sum(d * d, axis: -1))
        let freq = exp(-log(MLXArray(Float(10000))) * MLXArray(Int32(0)..<Int32(nf)).asType(.float32) / Float(nf))
        let ang = dist.expandedDimensions(axis: -1) * freq
        let sc = concatenated([sin(ang), cos(ang)], axis: -1)
        var P = linear(sc, proj) * vmask
        P = P + linear(vmask.asType(.float32), pvm) * vmask
        return P
    }
}

struct PositionPairDistEmbedder {
    let pid, pvm: MLXArray
    init(_ w: Weights, _ p: String) {
        pid = w["\(p).process_inverse_dist.weight"]; pvm = w["\(p).process_valid_mask.weight"]
    }
    func callAsFunction(_ refPos: MLXArray, _ vmask: MLXArray) -> MLXArray {
        let d = refPos.expandedDimensions(axis: -2) - refPos.expandedDimensions(axis: -3)
        let norm = maximum(sum(d * d, axis: -1, keepDims: true), MLXArray(Float(1e-6)))
        let inv = 1.0 / (1.0 + norm)
        var P = linear(inv, pid) * vmask
        P = P + linear(vmask.asType(.float32), pvm) * vmask
        return P
    }
}

// blocks.RelativePositionEncodingWithIndexRemoval (r_max=32, s_max=2). Integer index math.
struct RelPosEncoding {
    let lin: MLXArray, r: Int32, s: Int32, ntp: Int32
    init(_ w: Weights, _ p: String, rMax: Int32 = 32, sMax: Int32 = 2) {
        lin = w["\(p).linear.weight"]; r = rMax; s = sMax; ntp = 2 * rMax + 2 + 1
    }
    func callAsFunction(_ feats: [String: MLXArray]) -> MLXArray {
        func col(_ a: MLXArray) -> MLXArray { a.expandedDimensions(axis: 1) }   // [I,1]
        func row(_ a: MLXArray) -> MLXArray { a.expandedDimensions(axis: 0) }   // [1,I]
        let asym = feats["asym_id"]!, ent = feats["entity_id"]!
        let res = feats["residue_index"]!, tok = feats["token_index"]!, sym = feats["sym_id"]!
        let upm = feats["unindexing_pair_mask"]! .> 0
        let samechain = col(asym) .== row(asym)
        let sameEnt = col(ent) .== row(ent)
        func clip(_ x: MLXArray, _ hi: Int32) -> MLXArray {
            minimum(maximum(x, MLXArray(Int32(0))), MLXArray(hi))
        }
        var dRes = MLX.which(samechain, clip(col(res) - row(res) + r, 2 * r), MLXArray(2 * r + 1))
        let sameres = col(res) .== row(res)
        let scr = (samechain.asType(.int32) * sameres.asType(.int32)) .> 0
        var dTok = MLX.which(scr, clip(col(tok) - row(tok) + r, 2 * r), MLXArray(2 * r + 1))
        let dChain = MLX.which(sameEnt, clip(col(sym) - row(sym) + s, 2 * s), MLXArray(2 * s + 1))
        dTok = MLX.which(upm, MLXArray(ntp - 1), dTok)
        dRes = MLX.which(upm, MLXArray(ntp - 1), dRes)
        func oneHot(_ d: MLXArray, _ n: Int32) -> MLXArray {
            (d.expandedDimensions(axis: -1) .== MLXArray(Int32(0)..<n)).asType(.float32)
        }
        let cat = concatenated([oneHot(dRes, ntp), oneHot(dTok, ntp),
                                sameEnt.expandedDimensions(axis: -1).asType(.float32),
                                oneHot(dChain, 2 * s + 2)], axis: -1)
        return linear(cat, lin)
    }
}

// encoders.TokenInitializer — feats -> (Q_L_init, C_L, P_LL, S_I, Z_II).
public struct TokenInitializer {
    let embTok, embA1, embA2: OneDFeatureEmbedder
    let tpt, tpa: Transition, downcastAtom: Downcast
    let psiLn, psiLin, zi, zj, ptb, pziLn, pziLin, pstLn, pstLin: MLXArray
    let rpe, rpe2: RelPosEncoding, rpeTok, refpos: PositionPairDistEmbedder
    let pf: [PairformerBlock], tr1: [Transition]
    let motif: SinusoidalDistEmbed
    let psl, psm, pzLn, pzLin, processPll, projectPll: MLXArray
    let pairMlp: [MLXArray]

    public init(_ w: Weights, _ p: String = "token_initializer", nPairformer: Int = 2, nHead: Int = 16) {
        embTok = OneDFeatureEmbedder(w, "\(p).token_1d_embedder")
        embA1 = OneDFeatureEmbedder(w, "\(p).atom_1d_embedder_1")
        embA2 = OneDFeatureEmbedder(w, "\(p).atom_1d_embedder_2")
        tpt = Transition(w, "\(p).transition_post_token"); tpa = Transition(w, "\(p).transition_post_atom")
        downcastAtom = Downcast(w, "\(p).downcast_atom")
        psiLn = w["\(p).process_s_init.0.weight"]; psiLin = w["\(p).process_s_init.1.weight"]
        zi = w["\(p).to_z_init_i.weight"]; zj = w["\(p).to_z_init_j.weight"]
        rpe = RelPosEncoding(w, "\(p).relative_position_encoding")
        rpe2 = RelPosEncoding(w, "\(p).relative_position_encoding2")
        ptb = w["\(p).process_token_bonds.weight"]
        rpeTok = PositionPairDistEmbedder(w, "\(p).ref_pos_embedder_tok")
        pf = (0..<nPairformer).map { PairformerBlock(w, "\(p).transformer_stack.\($0)", nHead) }
        pziLn = w["\(p).process_z_init.0.weight"]; pziLin = w["\(p).process_z_init.1.weight"]
        tr1 = (0..<2).map { Transition(w, "\(p).transition_1.\($0)") }
        pstLn = w["\(p).process_s_trunk.0.weight"]; pstLin = w["\(p).process_s_trunk.1.weight"]
        motif = SinusoidalDistEmbed(w, "\(p).motif_pos_embedder")
        refpos = PositionPairDistEmbedder(w, "\(p).ref_pos_embedder")
        psl = w["\(p).process_single_l.1.weight"]; psm = w["\(p).process_single_m.1.weight"]
        pzLn = w["\(p).process_z.0.weight"]; pzLin = w["\(p).process_z.1.weight"]
        pairMlp = [1, 3, 5].map { w["\(p).pair_mlp.\($0).weight"] }
        processPll = w["\(p).process_pll.weight"]; projectPll = w["\(p).project_pll.weight"]
    }

    public func callAsFunction(_ feats: [String: MLXArray]) -> [String: MLXArray] {
        let tokIdx = feats["atom_to_token_map"]!
        let L = tokIdx.dim(0), I = feats["restype"]!.dim(0)
        let ca = caIndices(feats["is_ca"]!)
        let lay = AtomTokenLayout(tokIdx)           // ragged atom<->token grid (static)
        var fx: [String: MLXArray] = [:]
        for (f, _) in embTok.emb + embA1.emb + embA2.emb { fx[f] = feats[f]!.asType(.float32) }

        // init_tokens
        var S = embTok(fx, I).expandedDimensions(axis: 0)
        S = S + tpt(S)
        let atomf = embA1(fx, L).expandedDimensions(axis: 0)
        S = downcastAtom(atomf, S, lay)
        S = S + tpa(S)
        S = linear(rmsNorm(S, psiLn), psiLin)
        // blocks.TokenInitializer: Z[i,j] = to_z_init_i(S)[j] + to_z_init_j(S)[i]
        var Z = linear(S, zi).expandedDimensions(axis: 1) + linear(S, zj).expandedDimensions(axis: 2)
        Z = Z + rpe(feats).expandedDimensions(axis: 0)
        let tb = feats["token_bonds"]!.asType(.float32).expandedDimensions(axis: 0).expandedDimensions(axis: -1)
        Z = Z + linear(tb, ptb)
        let uidCA = take(feats["ref_space_uid"]!.asType(.float32), ca, axis: 0)
        let vmaskTok = (uidCA.expandedDimensions(axis: 1) .== uidCA.expandedDimensions(axis: 0)).expandedDimensions(axis: -1)
        let refposCA = take(feats["ref_pos"]!.asType(.float32), ca, axis: 0)
        Z = Z + rpeTok(refposCA, vmaskTok.asType(.float32)).expandedDimensions(axis: 0)
        for blk in pf { (S, Z) = blk(S, Z) }
        Z = concatenated([Z, rpe2(feats).expandedDimensions(axis: 0)], axis: -1)
        Z = linear(rmsNorm(Z, pziLn), pziLin)
        for t in tr1 { Z = Z + t(Z) }

        // init_atoms
        let qLInit = embA2(fx, L)
        let pst = linear(rmsNorm(S[0], pstLn), pstLin)
        let cL = qLInit + take(pst, tokIdx, axis: 0)
        let rp = feats["ref_pos"]!.asType(.float32), mp = feats["motif_pos"]!.asType(.float32)
        let mfix = feats["is_motif_atom_with_fixed_coord"]!.asType(.float32)
        let vmaskM = (mfix.expandedDimensions(axis: 1) * mfix.expandedDimensions(axis: 0)).expandedDimensions(axis: -1)
        var P = motif(mp, vmaskM)
        let uid = feats["ref_space_uid"]!, seqm = feats["is_motif_atom_with_fixed_seq"]!.asType(.float32)
        let sameTok = (uid.expandedDimensions(axis: 1) .== uid.expandedDimensions(axis: 0)).asType(.float32)
        let hasSeq = seqm.expandedDimensions(axis: 1) * seqm.expandedDimensions(axis: 0)
        let vmaskR = (sameTok * hasSeq).expandedDimensions(axis: -1)
        P = P + refpos(rp, vmaskR)
        P = P + linear(relu(cL), psl).expandedDimensions(axis: 1) + linear(relu(cL), psm).expandedDimensions(axis: 0)
        let Zc = linear(rmsNorm(Z[0], pzLn), pzLin)
        P = P + take(take(Zc, tokIdx, axis: 0), tokIdx, axis: 1)
        var pm = P
        for W in pairMlp { pm = linear(relu(pm), W) }
        P = P + pm
        let pooled = pairwiseTokenMean(linear(P, processPll), lay)
        Z = Z + linear(pooled, projectPll).expandedDimensions(axis: 0)
        return ["Q_L_init": qLInit, "C_L": cL, "P_LL": P, "S_I": S[0], "Z_II": Z[0]]
    }
}
