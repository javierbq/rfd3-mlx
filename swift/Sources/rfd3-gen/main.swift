import Foundation
import MLX
import RFD3Core

extension String { func leftPad(_ n: Int) -> String { count >= n ? self : String(repeating: " ", count: n - count) + self } }

// Standalone RFD3 generation in Swift: feats -> TokenInitializer -> EDM sampler -> structure.
//   swift run -c release rfd3-gen [weights_dir] [steps] [recycle]
let args = CommandLine.arguments
let wdir = args.count > 1 ? args[1] : "../weights"
let steps = args.count > 2 ? Int(args[2])! : 200
let recycle = args.count > 3 ? Int(args[3])! : 2
let base = URL(fileURLWithPath: wdir)
let w = try Weights(contentsOf: base.appendingPathComponent("rfd3_core.safetensors"))
let fx = try Weights(contentsOf: base.appendingPathComponent("swift_fixture.safetensors"))
var feats: [String: MLXArray] = [:]
for (k, v) in fx.arrays where k.hasPrefix("feats.") { feats[String(k.dropFirst(6))] = v }

let sampler = Sampler(w, numTimesteps: steps, nRecycle: recycle, seed: 0)
let t0 = Date()
let r = sampler.generate(feats)
eval(r.X, r.idx)
let dt = Date().timeIntervalSince(t0)

// backbone validity: adjacent CA-CA distances
let isCA = feats["is_ca"]!.asArray(Int32.self)
let caPos = (0..<isCA.count).filter { isCA[$0] != 0 }
let X = r.X[0]                                   // [L,3]
let caCoords = X[MLXArray(caPos.map { Int32($0) })]   // [I,3]
let diff = caCoords[1...] - caCoords[..<(caCoords.dim(0) - 1)]
let dists = sqrt(sum(diff * diff, axis: -1))
eval(dists)
let dArr = dists.asArray(Float.self)
let mean = dArr.reduce(0, +) / Float(dArr.count)
let finite = X.asArray(Float.self).allSatisfy { $0.isFinite }
let seq = r.idx[0].asArray(Int32.self).map { $0 < 20 ? Array("ARNDCQEGHILKMFPSTWYV")[Int($0)] : "X" }

print("=== RFD3 Swift generation (steps=\(steps), recycle=\(recycle)) ===")
print(String(format: "wall-clock: %.2f s  (%.1f ms/step)", dt, dt / Double(steps) * 1000))
print("atoms=\(X.dim(0))  finite=\(finite)")
print(String(format: "CA-CA adjacent: mean %.2f A  min %.2f  max %.2f  (physical ~3.8)",
             mean, dArr.min()!, dArr.max()!))
print("sequence (\(seq.count) aa): \(String(seq))")

// --- write a PDB (real atoms N/CA/C/O/CB; atom names decoded from feats) ---
let names = feats["ref_atom_name_chars"]!.reshaped([X.dim(0), 4, 64])
let nameIdx = argMax(names, axis: -1).asArray(Int32.self)   // [L*4]
let tokIdx = feats["atom_to_token_map"]!.asArray(Int32.self)
let aa3 = ["ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
           "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"]
let seqIdx = r.idx[0].asArray(Int32.self)
let coords = X.asArray(Float.self)
let real: Set<String> = ["N", "CA", "C", "O", "CB"]
var lines: [String] = [], serial = 1
for a in 0..<X.dim(0) {
    let nm = String((0..<4).compactMap { c -> Character? in
        let ci = Int(nameIdx[a * 4 + c]); return ci > 0 ? Character(UnicodeScalar(ci + 32)!) : nil })
    if !real.contains(nm) { continue }
    let res = Int(tokIdx[a]); let rn = seqIdx[res] < 20 ? aa3[Int(seqIdx[res])] : "UNK"
    let (x, y, z) = (coords[a*3], coords[a*3+1], coords[a*3+2])
    let an = nm.count >= 4 ? nm : " " + nm.padding(toLength: 3, withPad: " ", startingAt: 0)
    let ser = String(serial).leftPad(5), rid = String(res + 1).leftPad(4)
    let cx = String(format: "%8.3f", x), cy = String(format: "%8.3f", y), cz = String(format: "%8.3f", z)
    lines.append("ATOM  \(ser) \(an) \(rn.leftPad(3)) A\(rid)    \(cx)\(cy)\(cz)  1.00  0.00          \(String(nm.first!).leftPad(2))")
    serial += 1
}
lines.append("TER"); lines.append("END")
let pdbURL = base.appendingPathComponent("swift_generated.pdb")
try (lines.joined(separator: "\n") + "\n").write(to: pdbURL, atomically: true, encoding: .utf8)
print("wrote \(serial - 1) atoms -> \(pdbURL.path)")
