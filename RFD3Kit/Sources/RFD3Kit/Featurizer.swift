import Foundation
import MLX

// On-device RFD3 featurizer for the protein-target + protein-binder-design subset.
// For an all-protein system RFD3 bypasses the reference-conformer machinery (ref_pos,
// ref_element, ref_charge, ref_mask are all zero/degenerate); target structure enters ONLY
// through motif_pos (real coords). token_bonds / unindexing_pair_mask / RASA / donor-acceptor
// / symmetry are all zero. So featurization = constant per-AA atom14 tables + index assembly.
// Verified feat-by-feat against the real AtomWorks pipeline (see rfd3-featurize CLI).

// atom14 "dense" scheme: per residue, the resolved atoms in CCD order paired with the generic
// slot name that goes into ref_atom_name_chars (N,CA,C,O,CB,V0..V8). Gaps (CYS→V1, ASP skips
// V2, GLU skips V3) are intrinsic to the dense scheme. Transcribed from rfd3.constants dense.
private let BACKBONE: [(String, String)] = [("N", "N"), ("CA", "CA"), ("C", "C"), ("O", "O")]
private func t(_ cb: Bool, _ side: [(String, String)]) -> [(String, String)] {
    BACKBONE + (cb ? [("CB", "CB")] : []) + side
}
let DENSE_TEMPLATE: [String: [(real: String, slot: String)]] = [
    "ALA": t(true, []),
    "ARG": t(true, [("CG","V0"),("CD","V1"),("NE","V2"),("CZ","V3"),("NH1","V4"),("NH2","V5")]),
    "ASN": t(true, [("CG","V0"),("OD1","V1"),("ND2","V2")]),
    "ASP": t(true, [("CG","V0"),("OD1","V1"),("OD2","V3")]),
    "CYS": t(true, [("SG","V1")]),
    "GLN": t(true, [("CG","V0"),("CD","V1"),("OE1","V2"),("NE2","V3")]),
    "GLU": t(true, [("CG","V0"),("CD","V1"),("OE1","V2"),("OE2","V4")]),
    "GLY": t(false, []),
    "HIS": t(true, [("CG","V0"),("ND1","V1"),("CD2","V2"),("CE1","V3"),("NE2","V4")]),
    "ILE": t(true, [("CG1","V0"),("CG2","V1"),("CD1","V2")]),
    "LEU": t(true, [("CG","V0"),("CD1","V1"),("CD2","V2")]),
    "LYS": t(true, [("CG","V0"),("CD","V1"),("CE","V2"),("NZ","V3")]),
    "MET": t(true, [("CG","V0"),("SD","V1"),("CE","V2")]),
    "PHE": t(true, [("CG","V0"),("CD1","V1"),("CD2","V2"),("CE1","V3"),("CE2","V4"),("CZ","V5")]),
    "PRO": t(true, [("CG","V0"),("CD","V1")]),
    "SER": t(true, [("OG","V0")]),
    "THR": t(true, [("OG1","V0"),("CG2","V1")]),
    "TRP": t(true, [("CG","V0"),("CD1","V1"),("CD2","V2"),("NE1","V3"),("CE2","V4"),("CE3","V5"),("CZ2","V6"),("CZ3","V7"),("CH2","V8")]),
    "TYR": t(true, [("CG","V0"),("CD1","V1"),("CD2","V2"),("CE1","V3"),("CE2","V4"),("CZ","V5"),("OH","V6")]),
    "VAL": t(true, [("CG1","V0"),("CG2","V1")]),
]
// AF3SequenceEncoding restype index: 0..19 alphabetical by 3-letter code; diffused binder = 31 (GAP).
private let RESTYPE_ORDER = ["ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
                             "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"]
let RESTYPE_IDX: [String: Int] = Dictionary(uniqueKeysWithValues: RESTYPE_ORDER.enumerated().map { ($1, $0) })
let BINDER_GAP = 31
private let BINDER_SLOTS = ["N","CA","C","O","CB","V0","V1","V2","V3","V4","V5","V6","V7","V8"]

// atom-name -> [256] one-hot (4 chars, ord(c)-32 into 64, flat). space -> 0.
private func nameChars(_ name: String) -> [Int] {
    var idx = [0, 0, 0, 0]
    for (i, c) in name.prefix(4).unicodeScalars.enumerated() { idx[i] = max(0, min(63, Int(c.value) - 32)) }
    return idx
}

public struct FeatSet {
    public let feats: [String: MLXArray]
    public let coordToBeNoised: MLXArray     // [1, L, 3]
    /// The translation the featurizer applied: every coordinate in `coordToBeNoised` —
    /// and therefore every coordinate the sampler produces — is `input - origin`.
    ///
    /// Public because a host that renders a MID-ROLLOUT frame has no other way to place
    /// it: the final PDB's frame can be recovered from its own target atoms, but a frame
    /// arriving during the run carries no such anchor the host can cheaply match. Without
    /// this a live frame lands tens of Angstrom from the target it was designed against.
    public let origin: SIMD3<Float>
}

public enum Featurizer {
    /// Build RFD3 feats for a de-novo binder to `target` (contiguous protein window), with
    /// token-level `hotspots` (indices into target) and a diffused binder of `binderLen` residues.
    public static func binderDesign(target: [PDBResidue], hotspots: [Int], binderLen: Int) -> FeatSet {
        // --- per-token / per-atom layout: binder tokens first (asym 0), then target (asym 1) ---
        let hotSet = Set(hotspots)
        // target token atom lists (resolved atoms in CCD order) + real coords
        struct Tok { let restype: Int; let isTarget: Bool; let isHot: Bool
                     let slots: [String]; let coords: [(Float, Float, Float)] }
        var toks: [Tok] = []
        for _ in 0..<binderLen {
            toks.append(Tok(restype: BINDER_GAP, isTarget: false, isHot: false,
                            slots: BINDER_SLOTS, coords: Array(repeating: (0, 0, 0), count: 14)))
        }
        for (ti, res) in target.enumerated() {
            guard let tmpl = DENSE_TEMPLATE[res.resName], let ri = RESTYPE_IDX[res.resName] else { continue }
            var byName: [String: (Float, Float, Float)] = [:]
            for a in res.atoms { byName[a.name] = a.xyz }
            var slots: [String] = [], coords: [(Float, Float, Float)] = []
            for (real, slot) in tmpl where byName[real] != nil {     // resolved atoms only
                slots.append(slot); coords.append(byName[real]!)
            }
            toks.append(Tok(restype: ri, isTarget: true, isHot: hotSet.contains(ti),
                            slots: slots, coords: coords))
        }

        // --- origin (infer_ori_from_hotspots): hotspot COM + 10Å along core->hotspot normal ---
        let hotAtoms = toks.filter { $0.isHot }.flatMap { $0.coords }
        let tgtAtoms = toks.filter { $0.isTarget }.flatMap { $0.coords }
        func mean(_ v: [(Float,Float,Float)]) -> (Float,Float,Float) {
            let n = Float(max(v.count, 1))
            return (v.reduce(0){$0+$1.0}/n, v.reduce(0){$0+$1.1}/n, v.reduce(0){$0+$1.2}/n)
        }
        var origin = mean(tgtAtoms)                                  // fallback = target COM
        if !hotAtoms.isEmpty {
            let hcom = mean(hotAtoms)
            let nearby = tgtAtoms.filter { a in hotAtoms.contains { h in
                let d = (a.0-h.0,a.1-h.1,a.2-h.2); return d.0*d.0+d.1*d.1+d.2*d.2 <= 144 } }  // 12Å
            let ncom = mean(nearby.isEmpty ? tgtAtoms : nearby)
            var dir = (hcom.0-ncom.0, hcom.1-ncom.1, hcom.2-ncom.2)
            let nrm = (dir.0*dir.0+dir.1*dir.1+dir.2*dir.2).squareRoot()
            if nrm > 1e-6 { dir = (dir.0/nrm, dir.1/nrm, dir.2/nrm) }
            origin = (hcom.0 + 10*dir.0, hcom.1 + 10*dir.1, hcom.2 + 10*dir.2)
        }

        // --- assemble flat feature buffers ---
        let I = toks.count
        let L = toks.reduce(0) { $0 + $1.slots.count }
        // token-level
        var restype = [Int32](repeating: 0, count: I * 32)
        var motifTokType = [Int32](repeating: 0, count: I * 3)
        var refPlddt = [Int32](repeating: 0, count: I)
        var asym = [Int32](repeating: 0, count: I), entity = [Int32](repeating: 0, count: I)
        var resIdx = [Int32](repeating: 0, count: I), tokIdx = [Int32](repeating: 0, count: I)
        var tokFixed = [Int32](repeating: 0, count: I)
        // atom-level
        var a2t = [Int32](repeating: 0, count: L), spaceUid = [Int32](repeating: 0, count: L)
        var isCA = [Int32](repeating: 0, count: L)
        var nameOH = [Float](repeating: 0, count: L * 256)
        var elementOH = [Float](repeating: 0, count: L * 128)
        var motifAtom = [Int32](repeating: 0, count: L), hotspot = [Float](repeating: 0, count: L)
        var motifPos = [Float](repeating: 0, count: L * 3)
        var tgtResCount = 0, ai = 0
        for (t, tok) in toks.enumerated() {
            restype[t * 32 + tok.restype] = 1
            motifTokType[t * 3 + (tok.isTarget ? 1 : 0)] = 1
            refPlddt[t] = tok.isTarget ? 0 : 1
            asym[t] = tok.isTarget ? 1 : 0; entity[t] = tok.isTarget ? 1 : 0
            tokIdx[t] = Int32(t)
            tokFixed[t] = tok.isTarget ? 1 : 0
            if tok.isTarget { resIdx[t] = Int32(tgtResCount); tgtResCount += 1 } else { resIdx[t] = Int32(t) }
            for (si, slot) in tok.slots.enumerated() {
                a2t[ai] = Int32(t); spaceUid[ai] = Int32(t)
                isCA[ai] = slot == "CA" ? 1 : 0
                elementOH[ai * 128 + 0] = 1
                for (ci, ch) in nameChars(slot).enumerated() { nameOH[ai * 256 + ci * 64 + ch] = 1 }
                if tok.isTarget {
                    motifAtom[ai] = 1
                    hotspot[ai] = tok.isHot ? 1 : 0
                    let c = tok.coords[si]
                    motifPos[ai*3+0] = c.0 - origin.0; motifPos[ai*3+1] = c.1 - origin.1; motifPos[ai*3+2] = c.2 - origin.2
                }
                ai += 1
            }
        }

        func A(_ v: [Int32], _ s: [Int]) -> MLXArray { MLXArray(v, s) }
        func Af(_ v: [Float], _ s: [Int]) -> MLXArray { MLXArray(v, s) }
        let zAtomI = MLXArray([Int32](repeating: 0, count: L), [L])
        let zTok = MLXArray([Int32](repeating: 0, count: I), [I])
        var feats: [String: MLXArray] = [
            "restype": A(restype, [I, 32]),
            "ref_motif_token_type": A(motifTokType, [I, 3]),
            "ref_plddt": A(refPlddt, [I]),
            "is_non_loopy": Af([Float](repeating: 0, count: I), [I, 1]),
            "asym_id": A(asym, [I]), "entity_id": A(entity, [I]), "sym_id": zTok,
            "residue_index": A(resIdx, [I]), "token_index": A(tokIdx, [I]),
            "is_motif_token_with_fully_fixed_coord": A(tokFixed, [I]),
            "is_motif_token_unindexed": zTok,
            "token_bonds": Af([Float](repeating: 0, count: I * I), [I, I]),
            "unindexing_pair_mask": A([Int32](repeating: 0, count: I * I), [I, I]),
            "atom_to_token_map": A(a2t, [L]), "ref_space_uid": A(spaceUid, [L]),
            "is_ca": A(isCA, [L]),
            "ref_atom_name_chars": Af(nameOH, [L, 256]), "ref_element": Af(elementOH, [L, 128]),
            "ref_charge": zAtomI, "ref_mask": zAtomI, "ref_pos": Af([Float](repeating: 0, count: L * 3), [L, 3]),
            "ref_is_motif_atom_with_fixed_coord": A(motifAtom, [L]),
            "is_motif_atom_with_fixed_coord": A(motifAtom, [L]),
            "is_motif_atom_with_fixed_seq": A(motifAtom, [L]),
            "ref_is_motif_atom_unindexed": zAtomI, "is_motif_atom_unindexed": zAtomI,
            "has_zero_occupancy": zAtomI,
            "ref_atomwise_rasa": A([Int32](repeating: 0, count: L * 3), [L, 3]),
            "active_donor": zAtomI, "active_acceptor": zAtomI,
            "is_atom_level_hotspot": Af(hotspot, [L, 1]),
            "motif_pos": Af(motifPos, [L, 3]),
        ]
        // coord_to_be_noised == motif_pos here (target centered coords, binder 0).
        let coord = feats["motif_pos"]!.reshaped([1, L, 3])
        return FeatSet(feats: feats, coordToBeNoised: coord,
                       origin: SIMD3(origin.0, origin.1, origin.2))
    }
}
