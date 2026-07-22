import Foundation

// Minimal PDB parser + binder-design target selection. Parses ATOM records for the
// standard 20 amino acids, picks a compact ~W-residue target window (min radius of
// gyration — a real folding unit, not an arbitrary slice), and a small surface epitope
// patch for hotspots. Mirrors the Mac-side prep that produced the bundled albumin target.

public struct PDBAtom { public let name: String; public let element: String; public let xyz: (Float, Float, Float) }
public struct PDBResidue {
    public let chain: Character
    public let resSeq: Int
    public let resName: String        // 3-letter, e.g. "ALA"
    public var atoms: [PDBAtom]
    public var ca: (Float, Float, Float)? { atoms.first { $0.name == "CA" }?.xyz }
}

public let STD_AA3: Set<String> = ["ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
                                   "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"]

public enum PDBParse {
    /// Parse ATOM records into per-chain residues (standard AAs only, first altloc/model).
    public static func residues(from text: String) -> [PDBResidue] {
        var out: [PDBResidue] = []
        var curKey: String? = nil
        for raw in text.split(separator: "\n", omittingEmptySubsequences: false) {
            let line = String(raw)
            guard line.hasPrefix("ATOM") else {
                if line.hasPrefix("ENDMDL") { break }        // first model only
                continue
            }
            guard line.count >= 54 else { continue }
            func slice(_ a: Int, _ b: Int) -> String {
                let s = line.index(line.startIndex, offsetBy: a)
                let e = line.index(line.startIndex, offsetBy: min(b, line.count))
                return String(line[s..<e]).trimmingCharacters(in: .whitespaces)
            }
            let alt = slice(16, 17)
            if !(alt.isEmpty || alt == "A") { continue }      // first altloc
            let resName = slice(17, 20)
            guard STD_AA3.contains(resName) else { continue }
            let chain = Character(slice(21, 22).isEmpty ? " " : slice(21, 22))
            let resSeq = Int(slice(22, 26)) ?? 0
            let name = slice(12, 16)
            guard let x = Float(slice(30, 38)), let y = Float(slice(38, 46)), let z = Float(slice(46, 54))
            else { continue }
            var element = slice(76, 78)
            if element.isEmpty { element = String(name.first { $0.isLetter } ?? "C") }
            let key = "\(chain)|\(resSeq)|\(resName)"
            if key != curKey {
                out.append(PDBResidue(chain: chain, resSeq: resSeq, resName: resName, atoms: []))
                curKey = key
            }
            out[out.count - 1].atoms.append(PDBAtom(name: name, element: element, xyz: (x, y, z)))
        }
        return out
    }

    static func rg(_ pts: [(Float, Float, Float)]) -> Float {
        let n = Float(pts.count)
        let cx = pts.reduce(0) { $0 + $1.0 } / n, cy = pts.reduce(0) { $0 + $1.1 } / n, cz = pts.reduce(0) { $0 + $1.2 } / n
        let v = pts.reduce(Float(0)) { $0 + ($1.0-cx)*($1.0-cx) + ($1.1-cy)*($1.1-cy) + ($1.2-cz)*($1.2-cz) }
        return (v / n).squareRoot()
    }

    public struct Target {
        public let residues: [PDBResidue]      // the compact target window (contiguous, one chain)
        public let hotspots: [Int]             // indices into `residues` (surface epitope patch)
        public let chain: Character
    }

    /// Pick the most compact contiguous window (≈targetLen residues) of a single chain by
    /// radius of gyration, then a small clustered surface patch as hotspots. Keeps the target a
    /// real folding unit and bounds size for on-device memory.
    public static func selectTarget(_ residues: [PDBResidue], targetLen: Int = 95,
                                    nHotspots: Int = 3) -> Target? {
        // group by chain, keep chains with CA
        var byChain: [Character: [PDBResidue]] = [:]
        for r in residues where r.ca != nil { byChain[r.chain, default: []].append(r) }
        var best: (rg: Float, win: [PDBResidue], ch: Character)? = nil
        for (ch, res) in byChain {
            let sorted = res.sorted { $0.resSeq < $1.resSeq }
            let W = min(targetLen, sorted.count)
            if W < 20 { continue }
            for s in 0...(sorted.count - W) {
                let win = Array(sorted[s..<(s + W)])
                let g = rg(win.map { $0.ca! })
                if best == nil || g < best!.rg { best = (g, win, ch) }
            }
        }
        guard let b = best else { return nil }
        let win = b.win
        let cas = win.map { $0.ca! }
        let n = Float(cas.count)
        let com = (cas.reduce(0){$0+$1.0}/n, cas.reduce(0){$0+$1.1}/n, cas.reduce(0){$0+$1.2}/n)
        func d2(_ p: (Float,Float,Float), _ q: (Float,Float,Float)) -> Float {
            (p.0-q.0)*(p.0-q.0)+(p.1-q.1)*(p.1-q.1)+(p.2-q.2)*(p.2-q.2)
        }
        let dist = cas.map { d2($0, com).squareRoot() }
        let thresh = dist.sorted()[Int(0.6 * Double(dist.count))]      // top 40% = surface
        let surf = (0..<win.count).filter { dist[$0] > thresh }
        let seed = (0..<win.count).max { dist[$0] < dist[$1] }!         // most exposed
        var patch: [Int] = []
        for i in surf.sorted(by: { d2(cas[$0], cas[seed]) < d2(cas[$1], cas[seed]) }) {
            if patch.allSatisfy({ d2(cas[i], cas[$0]).squareRoot() > 5 }) { patch.append(i) }
            if patch.count == nHotspots { break }
        }
        return Target(residues: win, hotspots: patch, chain: b.ch)
    }
}
