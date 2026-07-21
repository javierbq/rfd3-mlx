import Foundation
import MLX
import RFD3Core

// Verify the Swift featurizer against the real AtomWorks pipeline: featurize the same albumin
// IIA binder input (target chain A 208-297, hotspots A245/248/250, 55-res binder) and diff
// every feature tensor vs the bundled oracle (albumin_binder.safetensors, from the Python run).
//   swift run -c release rfd3-featurize <repo_dir>
Device.setDefault(device: CommandLine.arguments.contains("gen") ? Device.gpu : Device.cpu)
let repo = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : ".."
let base = URL(fileURLWithPath: repo)

let pdb = try String(contentsOf: base.appendingPathComponent("oracle/targets/1AO6.pdb"), encoding: .utf8)
let allRes = PDBParse.residues(from: pdb)
let target = allRes.filter { $0.chain == "A" && (208...297).contains($0.resSeq) }.sorted { $0.resSeq < $1.resSeq }
print("target residues parsed: \(target.count) (expect 90)")
// hotspots A245,A248,A250 -> indices within the 208-start window
let hot = [245, 248, 250].compactMap { rs in target.firstIndex { $0.resSeq == rs } }
print("hotspot indices: \(hot)")

let fs = Featurizer.binderDesign(target: target, hotspots: hot, binderLen: 55)
for k in ["atom_to_token_map", "restype", "is_ca", "motif_pos"] { eval(fs.feats[k]!) }

let oracle = try Weights(contentsOf: base.appendingPathComponent("weights/albumin_binder.safetensors"))
var oref: [String: MLXArray] = [:]
for (k, v) in oracle.arrays where k.hasPrefix("feats.") { oref[String(k.dropFirst(6))] = v }

var allOK = true
func cmp(_ name: String) {
    guard let got = fs.feats[name] else { print("  [MISS] \(name) not produced"); allOK = false; return }
    guard let ref = oref[name] else { print("  [skip] \(name) (not in oracle)"); return }
    let g = got.asType(.float32), r = ref.asType(.float32)
    if g.shape != r.shape { print("  [FAIL] \(name) shape \(g.shape) vs \(r.shape)"); allOK = false; return }
    let d = abs(g - r).max().item(Float.self)
    let ok = d < 1e-3
    allOK = allOK && ok
    print(String(format: "  [%@] %-38@ max|d|=%.3e shape=%@", ok ? "PASS" : "FAIL",
                 name as NSString, d, "\(g.shape)" as NSString))
}
print("\n=== featurizer parity vs oracle ===")
for k in fs.feats.keys.sorted() { cmp(k) }
// coord_to_be_noised
if let oc = oracle.arrays["coord_to_be_noised"] {
    let d = abs(fs.coordToBeNoised.asType(.float32) - oc.reshaped(fs.coordToBeNoised.shape).asType(.float32)).max().item(Float.self)
    let ok = d < 1e-3; allOK = allOK && ok
    print(String(format: "  [%@] %-38@ max|d|=%.3e", ok ? "PASS" : "FAIL", "coord_to_be_noised" as NSString, d))
}
print(allOK ? "\nRESULT: FEATURIZER MATCHES ORACLE ✓" : "\nRESULT: MISMATCHES ✗")

// end-to-end: generate FROM the Swift-featurized feats (the real on-device app path) and
// check the target stays fixed + the binder docks. Pass `gen` as arg 2. Uses GPU by default.
if CommandLine.arguments.contains("gen") {
    print("\n=== end-to-end: featurize -> sample (200 steps) ===")
    let w = try Weights(contentsOf: base.appendingPathComponent("weights/rfd3_core.safetensors"))
    let r = Sampler(w, numTimesteps: 200, nRecycle: 2, seed: 0)
        .generate(fs.feats, coordToBeNoised: fs.coordToBeNoised)
    eval(r.X, r.idx)
    let X = r.X[0].asArray(Float.self)
    let asymA = fs.feats["asym_id"]!.asArray(Int32.self)
    let tok = fs.feats["atom_to_token_map"]!.asArray(Int32.self)
    let isca = fs.feats["is_ca"]!.asArray(Int32.self)
    var caByTok: [Int: (Float,Float,Float)] = [:]
    for a in 0..<isca.count where isca[a] != 0 { caByTok[Int(tok[a])] = (X[a*3],X[a*3+1],X[a*3+2]) }
    let bind = (0..<asymA.count).filter { asymA[$0]==0 }, targ = (0..<asymA.count).filter { asymA[$0]==1 }
    var minI = Float.greatestFiniteMagnitude, buried = 0
    let tcom = { () -> (Float,Float,Float) in let c = targ.map{caByTok[$0]!}; let n=Float(c.count)
        return (c.reduce(0){$0+$1.0}/n,c.reduce(0){$0+$1.1}/n,c.reduce(0){$0+$1.2}/n) }()
    let trad = targ.map { d in let c=caByTok[d]!; return ((c.0-tcom.0)*(c.0-tcom.0)+(c.1-tcom.1)*(c.1-tcom.1)+(c.2-tcom.2)*(c.2-tcom.2)).squareRoot() }.max()!
    for i in bind {
        let b = caByTok[i]!
        if ((b.0-tcom.0)*(b.0-tcom.0)+(b.1-tcom.1)*(b.1-tcom.1)+(b.2-tcom.2)*(b.2-tcom.2)).squareRoot() < trad*0.7 { buried += 1 }
        for j in targ { let c=caByTok[j]!
            let d=((b.0-c.0)*(b.0-c.0)+(b.1-c.1)*(b.1-c.1)+(b.2-c.2)*(b.2-c.2)).squareRoot(); minI=min(minI,d) }
    }
    print(String(format: "binder %d / target %d | interface min %.2f A | binder buried %d/%d (0=docked)",
                 bind.count, targ.count, minI, buried, bind.count))
}
exit(allOK ? 0 : 1)
