import SwiftUI
import MLX
import RFD3Core

// On-device RFD3 generation. Loads bundled weights + example feats, runs the EDM sampler
// on the GPU (Metal via mlx-swift), reports wall-clock + backbone validity.
final class GenModel: ObservableObject {
    @Published var status = "Ready"
    @Published var running = false
    @Published var result = ""

    private var weights: Weights?
    private var feats: [String: MLXArray]?

    enum Err: LocalizedError {
        case msg(String)
        var errorDescription: String? { if case .msg(let s) = self { return s }; return nil }
    }

    func generate(steps: Int, recycle: Int) {
        running = true; result = ""; status = "Loading weights…"
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                if self.weights == nil {
                    guard let wURL = Bundle.main.url(forResource: "rfd3_core", withExtension: "safetensors"),
                          let fURL = Bundle.main.url(forResource: "swift_fixture", withExtension: "safetensors")
                    else {
                        throw Err.msg("Bundle missing weights. Copy rfd3_core.safetensors + "
                                    + "swift_fixture.safetensors into swift/Resources/ before building.")
                    }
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

                let isCA = feats["is_ca"]!.asArray(Int32.self)
                let caPos = (0..<isCA.count).filter { isCA[$0] != 0 }.map { Int32($0) }
                let caC = r.X[0][MLXArray(caPos)]
                let diff = caC[1...] - caC[..<(caC.dim(0) - 1)]
                let dists = sqrt(sum(diff * diff, axis: -1)); eval(dists)
                let dArr = dists.asArray(Float.self)
                let mean = dArr.reduce(0, +) / Float(dArr.count)
                let seq = String(r.idx[0].asArray(Int32.self).map {
                    $0 < 20 ? Array("ARNDCQEGHILKMFPSTWYV")[Int($0)] : "X" })
                let finite = r.X.asArray(Float.self).allSatisfy { $0.isFinite }
                let out = String(format: "%d steps × %d recycle · %.1f s (%.0f ms/step)\n"
                               + "CA–CA mean %.2f Å  (valid ≈ 3.8) · finite=%@\n%@",
                                 steps, recycle, dt, dt / Double(steps) * 1000, mean,
                                 finite ? "yes" : "no", seq as NSString)
                DispatchQueue.main.async { self.result = out; self.status = "Done ✅"; self.running = false }
            } catch {
                DispatchQueue.main.async {
                    self.status = "Error: \(error.localizedDescription)"; self.running = false
                }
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
                        label: { Label(model.running ? "Generating…" : "Generate",
                                       systemImage: "wand.and.stars") }
                        .disabled(model.running)
                    if model.running { HStack { ProgressView(); Text(model.status).font(.caption) } }
                }
                if !model.result.isEmpty {
                    Section("Result") {
                        Text(model.result).font(.system(.footnote, design: .monospaced))
                    }
                } else {
                    Section("Status") { Text(model.status).font(.caption) }
                }
            }
            .navigationTitle("RFD3")
        }
    }
}
