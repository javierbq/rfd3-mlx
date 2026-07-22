// RFD3Output.swift — internal helpers that turn the sampler's coordinate tensor into the public
// outputs: a two-chain PDB (A = fixed target, B = designed binder) and the geometry/interface Stats.
import Foundation
import MLX

private let AA3 = ["ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
                   "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"]
private let REAL_ATOMS: Set<String> = ["N", "CA", "C", "O", "CB"]

private func lpad(_ s: String, _ n: Int) -> String {
    s.count >= n ? s : String(repeating: " ", count: n - s.count) + s
}

extension RFD3Model {

    /// Decode the atom names the featurizer encoded into `ref_atom_name_chars` ([L,4,64] char one-hot).
    static func atomNames(_ feats: [String: MLXArray], _ L: Int) -> [String] {
        let idx = argMax(feats["ref_atom_name_chars"]!.reshaped([L, 4, 64]), axis: -1).asArray(Int32.self)
        return (0 ..< L).map { a in
            String((0 ..< 4).compactMap { c -> Character? in
                let ci = Int(idx[a * 4 + c]); return ci > 0 ? Character(UnicodeScalar(ci + 32)!) : nil })
        }
    }

    /// Build a PDB: chain A = target (asym_id 1, fixed), chain B = binder (asym_id 0, designed).
    static func makePDB(_ X: MLXArray, _ seqIdx: [Int32], _ feats: [String: MLXArray]) -> String {
        let L = X.dim(1)
        let names = atomNames(feats, L)
        let tok = feats["atom_to_token_map"]!.asArray(Int32.self)
        let asym = feats["asym_id"]!.asArray(Int32.self)
        let coords = X[0].asArray(Float.self)
        // per-chain 1-based residue numbering
        var resNum = [Int](repeating: 0, count: asym.count)
        var counters = [Int32: Int]()
        for t in 0 ..< asym.count { counters[asym[t], default: 0] += 1; resNum[t] = counters[asym[t]]! }
        var lines: [String] = [], serial = 1
        for a in 0 ..< L {
            let nm = names[a]
            guard REAL_ATOMS.contains(nm) else { continue }
            let t = Int(tok[a])
            let rn = seqIdx[t] < 20 ? AA3[Int(seqIdx[t])] : "UNK"
            let chain = asym[t] == 1 ? "A" : "B"
            let an = nm.count >= 4 ? nm : " " + nm.padding(toLength: 3, withPad: " ", startingAt: 0)
            let (x, y, z) = (coords[a*3], coords[a*3+1], coords[a*3+2])
            lines.append("ATOM  \(lpad(String(serial), 5)) \(an) \(lpad(rn, 3)) \(chain)\(lpad(String(resNum[t]), 4))    "
                       + String(format: "%8.3f%8.3f%8.3f", x, y, z) + "  1.00  0.00          "
                       + lpad(String(nm.first!), 2))
            serial += 1
        }
        lines.append("TER"); lines.append("END")
        return lines.joined(separator: "\n") + "\n"
    }

    /// CA-based geometry + interface metrics (mirrors the reference benchmark harness).
    static func computeStats(_ X: MLXArray, feats: [String: MLXArray], coord: MLXArray,
                             binderLen: Int, hotspots: [Int]) -> Stats {
        let L = X.dim(1)
        let tok = feats["atom_to_token_map"]!.asArray(Int32.self)
        let isCA = feats["is_ca"]!.asArray(Int32.self)
        let asym = feats["asym_id"]!.asArray(Int32.self)
        let motif = feats["is_motif_atom_with_fixed_coord"]!.asArray(Int32.self)
        let xs = X[0].asArray(Float.self)
        let cs = coord.reshaped([L, 3]).asArray(Float.self)
        func v(_ a: Int, _ src: [Float]) -> SIMD3<Double> { SIMD3(Double(src[a*3]), Double(src[a*3+1]), Double(src[a*3+2])) }

        // representative CA atom per token
        var caAtom = [Int: Int]()
        for a in 0 ..< L where isCA[a] != 0 { caAtom[Int(tok[a])] = a }
        let I = asym.count
        let hotTokens = Set(hotspots.map { binderLen + $0 })
        var bca: [SIMD3<Double>] = [], tca: [SIMD3<Double>] = [], hca: [SIMD3<Double>] = []
        for t in 0 ..< I {
            guard let a = caAtom[t] else { continue }
            let p = v(a, xs)
            if asym[t] == 0 { bca.append(p) } else { tca.append(p); if hotTokens.contains(t) { hca.append(p) } }
        }
        func sq(_ d: SIMD3<Double>) -> Double { d.x*d.x + d.y*d.y + d.z*d.z }
        func dist(_ p: SIMD3<Double>, _ q: SIMD3<Double>) -> Double { sq(p - q).squareRoot() }
        // binder CA-CA
        var segs: [Double] = []
        for i in 1 ..< max(bca.count, 1) where bca.count > 1 { segs.append(dist(bca[i], bca[i-1])) }
        let caMean = segs.isEmpty ? 0 : segs.reduce(0, +) / Double(segs.count)
        let validPct = segs.isEmpty ? 0 : Double(segs.filter { $0 > 3.6 && $0 < 4.0 }.count) / Double(segs.count) * 100
        let com = bca.reduce(SIMD3<Double>(0,0,0), +) / Double(max(bca.count, 1))
        let rg = bca.isEmpty ? 0 : (bca.map { sq($0 - com) }.reduce(0, +) / Double(bca.count)).squareRoot()
        // interface
        var ifaceMin = Double.infinity, c8 = 0, hotMin = Double.infinity
        for p in bca {
            for q in tca { let d = dist(p, q); ifaceMin = min(ifaceMin, d); if d < 8 { c8 += 1 } }
            for q in hca { hotMin = min(hotMin, dist(p, q)) }
        }
        // target drift (should be ~0 — motif atoms are held fixed)
        var drift = 0.0
        for a in 0 ..< L where motif[a] != 0 { drift = max(drift, dist(v(a, xs), v(a, cs))) }
        return Stats(binderCACAmeanA: caMean, backboneValidPct: validPct, radiusOfGyrationA: rg,
                     interfaceMinA: ifaceMin.isFinite ? ifaceMin : 0, contactsUnder8A: c8,
                     binderToHotspotMinA: hotMin.isFinite ? hotMin : 0, targetDriftMaxA: drift)
    }
}
