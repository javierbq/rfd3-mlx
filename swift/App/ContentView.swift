import SwiftUI
import MLX
import RFD3Core

private extension String {
    func lpad(_ n: Int) -> String { count >= n ? self : String(repeating: " ", count: n - count) + self }
}

// Build a PDB (real backbone atoms N/CA/C/O/CB; names decoded from feats, residues from sequence).
private func makePDB(_ X: MLXArray, _ seqIdx: [Int32], _ feats: [String: MLXArray]) -> String {
    let L = X.dim(1)
    let names = argMax(feats["ref_atom_name_chars"]!.reshaped([L, 4, 64]), axis: -1).asArray(Int32.self)
    let tok = feats["atom_to_token_map"]!.asArray(Int32.self)
    let coords = X[0].asArray(Float.self)
    let aa3 = ["ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
               "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"]
    let real: Set<String> = ["N", "CA", "C", "O", "CB"]
    var lines: [String] = [], serial = 1
    for a in 0..<L {
        let nm = String((0..<4).compactMap { c -> Character? in
            let ci = Int(names[a * 4 + c]); return ci > 0 ? Character(UnicodeScalar(ci + 32)!) : nil })
        if !real.contains(nm) { continue }
        let res = Int(tok[a]); let rn = seqIdx[res] < 20 ? aa3[Int(seqIdx[res])] : "UNK"
        let an = nm.count >= 4 ? nm : " " + nm.padding(toLength: 3, withPad: " ", startingAt: 0)
        let (x, y, z) = (coords[a*3], coords[a*3+1], coords[a*3+2])
        lines.append("ATOM  \(String(serial).lpad(5)) \(an) \(rn.lpad(3)) A\(String(res+1).lpad(4))    "
                   + String(format: "%8.3f%8.3f%8.3f", x, y, z) + "  1.00  0.00          "
                   + String(nm.first!).lpad(2))
        serial += 1
    }
    lines.append("TER"); lines.append("END")
    return lines.joined(separator: "\n") + "\n"
}

final class GenModel: ObservableObject {
    @Published var status = "Ready"
    @Published var running = false
    @Published var result = ""
    @Published var pdbURL: URL?

    private var weights: Weights?
    private var feats: [String: MLXArray]?
    enum Err: LocalizedError { case msg(String); var errorDescription: String? { if case .msg(let s) = self { return s }; return nil } }

    func generate(steps: Int, recycle: Int) {
        running = true; result = ""; pdbURL = nil; status = "Loading weights…"
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                if self.weights == nil {
                    guard let wURL = Bundle.main.url(forResource: "rfd3_core", withExtension: "safetensors"),
                          let fURL = Bundle.main.url(forResource: "swift_fixture", withExtension: "safetensors")
                    else { throw Err.msg("Bundle missing weights (copy into Resources/).") }
                    let w = try Weights(contentsOf: wURL)
                    let fx = try Weights(contentsOf: fURL)
                    var f: [String: MLXArray] = [:]
                    for (k, v) in fx.arrays where k.hasPrefix("feats.") { f[String(k.dropFirst(6))] = v }
                    self.weights = w; self.feats = f
                }
                DispatchQueue.main.async { self.status = "Generating (\(steps) × \(recycle))…" }
                let feats = self.feats!
                let t0 = Date()
                let r = Sampler(self.weights!, numTimesteps: steps, nRecycle: recycle, seed: 0).generate(feats)
                eval(r.X, r.idx)
                let dt = Date().timeIntervalSince(t0)

                let seqI = r.idx[0].asArray(Int32.self)
                let isCA = feats["is_ca"]!.asArray(Int32.self)
                let caPos = (0..<isCA.count).filter { isCA[$0] != 0 }.map { Int32($0) }
                let caC = r.X[0][MLXArray(caPos)]
                let dv = caC[1...] - caC[..<(caC.dim(0)-1)]
                let dists = sqrt(sum(dv * dv, axis: -1)); eval(dists)
                let dArr = dists.asArray(Float.self); let mean = dArr.reduce(0, +) / Float(dArr.count)
                let seq = String(seqI.map { $0 < 20 ? Array("ARNDCQEGHILKMFPSTWYV")[Int($0)] : "X" })

                // write PDB to a shareable file
                let pdb = makePDB(r.X, seqI, feats)
                let url = FileManager.default.temporaryDirectory.appendingPathComponent("rfd3_design.pdb")
                try pdb.write(to: url, atomically: true, encoding: .utf8)

                let out = String(format: "%d steps × %d recycle · %.1f s (%.0f ms/step)\nCA–CA mean %.2f Å  (valid ≈ 3.8)\n%@",
                                 steps, recycle, dt, dt / Double(steps) * 1000, mean, seq as NSString)
                DispatchQueue.main.async {
                    self.result = out; self.pdbURL = url; self.status = "Done ✅"; self.running = false
                }
            } catch {
                DispatchQueue.main.async { self.status = "Error: \(error.localizedDescription)"; self.running = false }
            }
        }
    }
}

struct ContentView: View {
    @StateObject private var model = GenModel()
    @State private var steps = 200.0
    @State private var recycle = 2.0

    var body: some View {
        NavigationStack {
            Form {
                Section("RFD3 · on-device (mlx-swift)") {
                    Text("Generates a 50-residue de-novo backbone from the bundled example "
                       + "features, entirely on the GPU. No Python / PyTorch.")
                        .font(.footnote).foregroundStyle(.secondary)
                    Text("Device RAM: \(ProcessInfo.processInfo.physicalMemory / 1_000_000_000) GB")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Section("Sampler") {
                    Stepper("Timesteps: \(Int(steps))", value: $steps, in: 10...200, step: 10)
                    Stepper("Recycles: \(Int(recycle))", value: $recycle, in: 1...2)
                }
                Section {
                    Button { model.generate(steps: Int(steps), recycle: Int(recycle)) }
                        label: { Label(model.running ? "Generating…" : "Generate", systemImage: "wand.and.stars") }
                        .disabled(model.running)
                    if model.running { HStack { ProgressView(); Text(model.status).font(.caption) } }
                }
                if !model.result.isEmpty {
                    Section("Result") {
                        Text(model.result).font(.system(.footnote, design: .monospaced))
                        if let url = model.pdbURL {
                            ShareLink(item: url,
                                      preview: SharePreview("rfd3_design.pdb")) {
                                Label("Export / Open in RayMol…", systemImage: "square.and.arrow.up")
                            }
                        }
                    }
                } else {
                    Section("Status") { Text(model.status).font(.caption) }
                }
            }
            .navigationTitle("RFD3")
        }
    }
}
