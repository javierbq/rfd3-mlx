import SwiftUI
import UniformTypeIdentifiers
import MLX
import RFD3Core

private extension String {
    func lpad(_ n: Int) -> String { count >= n ? self : String(repeating: " ", count: n - count) + self }
}

enum Design: String, CaseIterable, Identifiable {
    case binder = "Binder to target"
    case monomer = "De-novo monomer"
    var id: String { rawValue }
    var fixture: String { self == .monomer ? "swift_fixture" : "albumin_binder" }
}

// Build a PDB (real backbone atoms N/CA/C/O/CB). Chains from asym_id (binder chain B,
// target chain A); residues numbered per chain; names decoded from feats, seq from design.
private func makePDB(_ X: MLXArray, _ seqIdx: [Int32], _ feats: [String: MLXArray]) -> String {
    let L = X.dim(1)
    let names = argMax(feats["ref_atom_name_chars"]!.reshaped([L, 4, 64]), axis: -1).asArray(Int32.self)
    let tok = feats["atom_to_token_map"]!.asArray(Int32.self)
    let asym = feats["asym_id"]!.asArray(Int32.self)          // [I]
    let coords = X[0].asArray(Float.self)
    let aa3 = ["ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
               "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"]
    let real: Set<String> = ["N", "CA", "C", "O", "CB"]
    let chainOf: [Int32: String] = [0: "B", 1: "A"]           // binder=B, target=A
    var resNum = [Int](repeating: 0, count: asym.count)
    for c in Set(asym).sorted() { var n = 1; for i in 0..<asym.count where asym[i] == c { resNum[i] = n; n += 1 } }
    var lines: [String] = [], serial = 1
    for a in 0..<L {
        let nm = String((0..<4).compactMap { c -> Character? in
            let ci = Int(names[a * 4 + c]); return ci > 0 ? Character(UnicodeScalar(ci + 32)!) : nil })
        if !real.contains(nm) { continue }
        let res = Int(tok[a]); let rn = seqIdx[res] < 20 ? aa3[Int(seqIdx[res])] : "UNK"
        let ch = chainOf[asym[res]] ?? "A"
        let an = nm.count >= 4 ? nm : " " + nm.padding(toLength: 3, withPad: " ", startingAt: 0)
        let (x, y, z) = (coords[a*3], coords[a*3+1], coords[a*3+2])
        lines.append("ATOM  \(String(serial).lpad(5)) \(an) \(rn.lpad(3)) \(ch)\(String(resNum[res]).lpad(4))    "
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
    @Published var progress: Double = 0        // 0…1 over the diffusion steps
    @Published var eta: String = ""            // "~1m 20s left"

    @Published var loadedName: String = ""     // "1ABC.pdb · chain A · 90 res · 3 hotspots"
    private var weights: Weights?
    private var cache: [String: ([String: MLXArray], MLXArray?)] = [:]
    private var loadedTarget: PDBParse.Target?
    enum Err: LocalizedError { case msg(String); var errorDescription: String? { if case .msg(let s) = self { return s }; return nil } }

    /// Parse a user-selected PDB, auto-pick a compact target domain + surface hotspots.
    func loadPDB(_ url: URL) {
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        do {
            let text = try String(contentsOf: url, encoding: .utf8)
            let residues = PDBParse.residues(from: text)
            guard let tgt = PDBParse.selectTarget(residues) else {
                throw Err.msg("No usable protein chain (≥20 standard residues) found in \(url.lastPathComponent).")
            }
            self.loadedTarget = tgt
            let hotRes = tgt.hotspots.map { "\(tgt.chain)\(tgt.residues[$0].resSeq)" }.joined(separator: ",")
            DispatchQueue.main.async {
                self.loadedName = "\(url.lastPathComponent) · chain \(tgt.chain) · \(tgt.residues.count) res · hotspots \(hotRes)"
                self.status = "Loaded target — ready to design."
            }
        } catch {
            DispatchQueue.main.async { self.status = "Load error: \(error.localizedDescription)" }
        }
    }

    static func fmt(_ s: Double) -> String {
        guard s.isFinite, s >= 0 else { return "…" }
        let t = Int(s.rounded())
        return t >= 60 ? "\(t / 60)m \(t % 60)s" : "\(t)s"
    }

    private func fixture(_ name: String) throws -> ([String: MLXArray], MLXArray?) {
        if let c = cache[name] { return c }
        guard let url = Bundle.main.url(forResource: name, withExtension: "safetensors")
        else { throw Err.msg("Bundle missing \(name).safetensors (copy into Resources/).") }
        let fx = try Weights(contentsOf: url)
        var f: [String: MLXArray] = [:]
        for (k, v) in fx.arrays where k.hasPrefix("feats.") { f[String(k.dropFirst(6))] = v }
        let out = (f, fx.arrays["coord_to_be_noised"])
        cache[name] = out
        return out
    }

    func generate(design: Design, steps: Int, recycle: Int, binderLen: Int, useLoaded: Bool) {
        running = true; result = ""; pdbURL = nil; status = "Loading weights…"; progress = 0; eta = ""
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                if self.weights == nil {
                    guard let wURL = Bundle.main.url(forResource: "rfd3_core", withExtension: "safetensors")
                    else { throw Err.msg("Bundle missing rfd3_core.safetensors.") }
                    self.weights = try Weights(contentsOf: wURL)
                }
                let feats: [String: MLXArray]; let coord: MLXArray?
                if design == .binder && useLoaded, let tgt = self.loadedTarget {
                    DispatchQueue.main.async { self.status = "Featurizing target…" }
                    let fset = Featurizer.binderDesign(target: tgt.residues, hotspots: tgt.hotspots, binderLen: binderLen)
                    feats = fset.feats; coord = fset.coordToBeNoised
                } else {
                    (feats, coord) = try self.fixture(design.fixture)
                }
                let t0 = Date()
                var loopStart = Date()
                let r = Sampler(self.weights!, numTimesteps: steps, nRecycle: recycle, seed: 0)
                    .generate(feats, coordToBeNoised: coord,
                        onPhase: { p in DispatchQueue.main.async { self.status = p; if p.hasPrefix("Diff") { loopStart = Date() } } },
                        onStep: { done, total in
                            let frac = Double(done) / Double(total)
                            let elapsed = Date().timeIntervalSince(loopStart)
                            let remain = elapsed / Double(done) * Double(total - done)
                            DispatchQueue.main.async {
                                self.progress = frac
                                self.eta = "step \(done)/\(total) · ~\(GenModel.fmt(remain)) left"
                            }
                        })
                eval(r.X, r.idx)
                let dt = Date().timeIntervalSince(t0)

                let seqI = r.idx[0].asArray(Int32.self)
                let isCA = feats["is_ca"]!.asArray(Int32.self)
                let caPos = (0..<isCA.count).filter { isCA[$0] != 0 }.map { Int32($0) }
                let caC = r.X[0][MLXArray(caPos)]                     // [I,3]
                let asym = feats["asym_id"]!.asArray(Int32.self)
                var summary: String

                if design == .binder && Set(asym).count > 1 {
                    let caArr = caC.asArray(Float.self)
                    let bind = (0..<asym.count).filter { asym[$0] == 0 }
                    let targ = (0..<asym.count).filter { asym[$0] == 1 }
                    // binder backbone CA–CA
                    var seg: [Float] = []
                    for k in 1..<bind.count where bind[k] == bind[k-1] + 1 {
                        let i = bind[k], j = bind[k-1]
                        let dx = caArr[i*3]-caArr[j*3], dy = caArr[i*3+1]-caArr[j*3+1], dz = caArr[i*3+2]-caArr[j*3+2]
                        seg.append((dx*dx+dy*dy+dz*dz).squareRoot())
                    }
                    let mean = seg.isEmpty ? 0 : seg.reduce(0,+)/Float(seg.count)
                    var minI = Float.greatestFiniteMagnitude, contacts = 0
                    for i in bind { for j in targ {
                        let dx = caArr[i*3]-caArr[j*3], dy = caArr[i*3+1]-caArr[j*3+1], dz = caArr[i*3+2]-caArr[j*3+2]
                        let d = (dx*dx+dy*dy+dz*dz).squareRoot(); minI = min(minI, d); if d < 8 { contacts += 1 }
                    } }
                    let bseq = String(bind.map { seqI[$0] < 20 ? Array("ARNDCQEGHILKMFPSTWYV")[Int(seqI[$0])] : "X" })
                    summary = String(format: "%d steps × %d · %.1f s (%.0f ms/step)\n"
                        + "binder %d res · target %d res (held fixed)\n"
                        + "binder CA–CA %.2f Å · interface min %.2f Å, %d contacts\n%@",
                        steps, recycle, dt, dt/Double(steps)*1000, bind.count, targ.count,
                        mean, minI, contacts, bseq as NSString)
                } else {
                    let dv = caC[1...] - caC[..<(caC.dim(0)-1)]
                    let dists = sqrt(sum(dv * dv, axis: -1)); eval(dists)
                    let dArr = dists.asArray(Float.self); let mean = dArr.reduce(0, +) / Float(dArr.count)
                    let seq = String(seqI.map { $0 < 20 ? Array("ARNDCQEGHILKMFPSTWYV")[Int($0)] : "X" })
                    summary = String(format: "%d steps × %d · %.1f s (%.0f ms/step)\nCA–CA mean %.2f Å  (valid ≈ 3.8)\n%@",
                        steps, recycle, dt, dt/Double(steps)*1000, mean, seq as NSString)
                }

                let pdb = makePDB(r.X, seqI, feats)
                let fname = design == .binder ? "albumin_binder.pdb" : "rfd3_design.pdb"
                let url = FileManager.default.temporaryDirectory.appendingPathComponent(fname)
                try pdb.write(to: url, atomically: true, encoding: .utf8)

                DispatchQueue.main.async {
                    self.result = summary; self.pdbURL = url; self.status = "Done ✅"; self.running = false
                }
            } catch {
                DispatchQueue.main.async { self.status = "Error: \(error.localizedDescription)"; self.running = false }
            }
        }
    }
}

struct ContentView: View {
    @StateObject private var model = GenModel()
    @State private var design: Design = .binder
    @State private var pdbCode = "1AO6"
    @State private var steps = 200.0
    @State private var recycle = 2.0
    @State private var useLoaded = false        // false = bundled albumin, true = loaded PDB
    @State private var showImporter = false
    @State private var binderLen = 55.0

    var body: some View {
        NavigationStack {
            Form {
                Section("RFD3 · on-device (mlx-swift)") {
                    Text("All-atom protein diffusion, entirely on the GPU. No Python / PyTorch.")
                        .font(.footnote).foregroundStyle(.secondary)
                    Text("Device RAM: \(ProcessInfo.processInfo.physicalMemory / 1_000_000_000) GB")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Section("Design") {
                    Picker("Mode", selection: $design) {
                        ForEach(Design.allCases) { Text($0.rawValue).tag($0) }
                    }.pickerStyle(.segmented)
                    if design == .binder {
                        Picker("Target", selection: $useLoaded) {
                            Text("Albumin (bundled)").tag(false)
                            Text("Load PDB…").tag(true)
                        }.pickerStyle(.segmented)
                        if useLoaded {
                            Button {
                                showImporter = true
                            } label: { Label("Choose PDB from Files…", systemImage: "doc.badge.plus") }
                            if model.loadedName.isEmpty {
                                Text("Pick a .pdb file. The most compact ~90-residue domain is chosen "
                                   + "as the target (a real folding unit) with an auto surface epitope; "
                                   + "featurized on-device — no server.")
                                    .font(.caption).foregroundStyle(.secondary)
                            } else {
                                Text(model.loadedName).font(.caption).foregroundStyle(.green)
                            }
                        } else {
                            Text("Human serum albumin (1AO6), subdomain IIA — the Sudlow site I "
                               + "drug-binding pocket. De-novo binder to a surface epitope; target fixed.")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    } else {
                        Text("Generates a 50-residue de-novo backbone from noise.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
                Section("Sampler") {
                    Stepper("Timesteps: \(Int(steps))", value: $steps, in: 10...200, step: 10)
                    Stepper("Recycles: \(Int(recycle))", value: $recycle, in: 1...2)
                    if design == .binder && useLoaded {
                        Stepper("Binder length: \(Int(binderLen))", value: $binderLen, in: 40...80, step: 5)
                    }
                    if design == .binder {
                        Text("Binder design is ~150 tokens — a few minutes at 200 steps. "
                           + "Lower the timesteps for a quicker preview.")
                            .font(.caption2).foregroundStyle(.secondary)
                    }
                }
                Section {
                    Button { model.generate(design: design, steps: Int(steps), recycle: Int(recycle),
                                            binderLen: Int(binderLen), useLoaded: useLoaded) }
                        label: { Label(model.running ? "Generating…" : "Generate", systemImage: "wand.and.stars") }
                        .disabled(model.running || (design == .binder && useLoaded && model.loadedName.isEmpty))
                    if model.running {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack { ProgressView(); Text(model.status).font(.caption) }
                            if model.progress > 0 {
                                ProgressView(value: model.progress)
                                Text(model.eta).font(.caption2).foregroundStyle(.secondary)
                                    .monospacedDigit()
                            }
                        }
                    }
                }
                if !model.result.isEmpty {
                    Section("Result") {
                        Text(model.result).font(.system(.footnote, design: .monospaced))
                        if let url = model.pdbURL {
                            ShareLink(item: url, preview: SharePreview(url.lastPathComponent)) {
                                Label("Export / Open in RayMol…", systemImage: "square.and.arrow.up")
                            }
                        }
                    }
                } else {
                    Section("Status") { Text(model.status).font(.caption) }
                }
            }
            .navigationTitle("RFD3")
            .fileImporter(isPresented: $showImporter,
                          allowedContentTypes: [UTType(filenameExtension: "pdb") ?? .data,
                                                UTType(filenameExtension: "ent") ?? .data,
                                                UTType(filenameExtension: "cif") ?? .data, .text],
                          allowsMultipleSelection: false) { result in
                if case .success(let urls) = result, let url = urls.first { model.loadPDB(url) }
            }
        }
    }
}
