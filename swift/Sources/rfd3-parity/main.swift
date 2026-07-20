import Foundation
import MLX
import RFD3Core

// Golden-vector parity for the MLX-Swift port vs the PyTorch oracle.
// Run on CPU: isolates correctness from Metal-vs-CPU fp32 drift, matches the Python
// parity harness, and avoids the `swift run` metallib-path issue (GPU works in-app).
//   swift run -c release rfd3-parity [weights_dir]
Device.setDefault(device: Device.cpu)
let wdir = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "../weights"
let base = URL(fileURLWithPath: wdir)
let w = try Weights(contentsOf: base.appendingPathComponent("rfd3_core.safetensors"))
let fix = try Weights(contentsOf: base.appendingPathComponent("swift_fixture.safetensors"))
print("loaded \(w.arrays.count) weights, \(fix.arrays.count) fixture arrays")

var allOK = true

func report(_ name: String, _ got: MLXArray, _ ref: MLXArray,
            atol: Float = 1e-4, rtol: Float = 1e-4) {
    let d = abs(got.asType(.float32) - ref.asType(.float32))
    let md = d.max().item(Float.self)
    let scale = abs(ref.asType(.float32)).max().item(Float.self) + 1e-12
    let rel = md / scale
    let ok = md <= atol || rel <= rtol
    allOK = allOK && ok
    print(String(format: "  [%@] %-22@  max|d|=%.3e  rel=%.2e", ok ? "PASS" : "FAIL",
                 name as NSString, md, rel))
}

// ---- sequence_head ----
print("== sequence_head ==")
let head = SequenceHead(w)
let (logits, idx) = head(fix["seqhead.A_I"])
eval(logits, idx)
report("seqhead.logits", logits, fix["seqhead.logits"])
let agree = (idx .== fix["seqhead.idx"]).asType(.float32).mean().item(Float.self)
let idxOK = agree == 1.0
allOK = allOK && idxOK
print(String(format: "  [%@] %-22@  top1=%.1f%%", idxOK ? "PASS" : "FAIL",
             "seqhead.indices" as NSString, agree * 100))

// ---- diffusion_transformer (18 blocks, 88% of params) ----
print("== diffusion_transformer ==")
let dit = DiffusionTransformer(w)
let ditOut = dit(fix["dit.A_I"], fix["dit.S_I"], fix["dit.Z_II"], fix["dit.indices"])
eval(ditOut)
report("diffusion_transformer", ditOut, fix["dit.out"])

print(allOK ? "\nRESULT: ALL PASS" : "\nRESULT: FAILURES")
exit(allOK ? 0 : 1)
