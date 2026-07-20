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

// ---- encoder (LocalAtomTransformer, sparse gather attention) ----
print("== encoder ==")
let enc = LocalAtomTransformer(w, "diffusion_module.encoder", nBlocks: 3, nHead: 4)
let encOut = enc(fix["enc.Q_L"], fix["enc.C_L"], fix["enc.P_LL"], fix["enc.indices"])
eval(encOut)
report("encoder", encOut, fix["enc.out"])

// ---- diffusion_token_encoder ----
print("== diffusion_token_encoder ==")
let dtok = DiffusionTokenEncoder(w)
let ca = caIndices(fix["feats.is_ca"])
let (dtS, dtZ) = dtok(fix["dtok.R_L"], fix["dtok.S_init"], fix["dtok.Z_init"], ca, dSelf: nil)
eval(dtS, dtZ)
report("dtok.S_I", dtS, fix["dtok.S_out"])
report("dtok.Z_II", dtZ, fix["dtok.Z_out"])

// ---- decoder (GatedCrossAttention up/down-cast) ----
print("== decoder ==")
let dec = Decoder(w)
let (decA, decQ) = dec(fix["dec.A_I"], fix["dec.S_I"], fix["dec.Q_L"], fix["dec.C_L"],
                       fix["dec.P_LL"], fix["dec.indices"])
eval(decA, decQ)
report("decoder.A_I", decA, fix["dec.A_out"])
report("decoder.Q_L", decQ, fix["dec.Q_out"])

// ---- diffusion_module (whole per-step forward + 2x recycle + self-cond) ----
print("== diffusion_module ==")
var feats: [String: MLXArray] = [:]
for (k, v) in fix.arrays where k.hasPrefix("feats.") { feats[String(k.dropFirst(6))] = v }
let dm = DiffusionModule(w, sigmaData: 16, nRecycle: 2)
let (dmX, dmLogits, dmIdx) = dm(fix["Xn"], fix["t"], feats: feats,
    qLInit: fix["init.Q_L_init"], cL0: fix["init.C_L"], pLL: fix["init.P_LL"],
    sI0: fix["init.S_I"], zII0: fix["init.Z_II"],
    attnIdx: fix["enc.indices"], dtIdx: fix["dt_indices"], caIdx: ca)
eval(dmX, dmLogits, dmIdx)
report("dm.X_L", dmX, fix["dm.X_L"])
report("dm.sequence_logits", dmLogits, fix["dm.sequence_logits_I"])
let dmAgree = (dmIdx .== fix["dm.sequence_indices_I"]).asType(.float32).mean().item(Float.self)
let dmOK = dmAgree == 1.0
allOK = allOK && dmOK
print(String(format: "  [%@] %-22@  top1=%.1f%%", dmOK ? "PASS" : "FAIL",
             "dm.sequence_indices" as NSString, dmAgree * 100))

// ---- token_initializer (feats -> init_out) ----
print("== token_initializer ==")
let ti = TokenInitializer(w)
let initOut = ti(feats)
eval(initOut["Q_L_init"]!, initOut["C_L"]!, initOut["P_LL"]!, initOut["S_I"]!, initOut["Z_II"]!)
report("init.Q_L_init", initOut["Q_L_init"]!, fix["init.Q_L_init"])
report("init.C_L", initOut["C_L"]!, fix["init.C_L"])
report("init.P_LL", initOut["P_LL"]!, fix["init.P_LL"])
report("init.S_I", initOut["S_I"]!, fix["init.S_I"])
report("init.Z_II", initOut["Z_II"]!, fix["init.Z_II"])

// ---- full network: feats -> token_initializer -> diffusion_module -> dm_out ----
print("== full_network (feats -> dm_out) ==")
let io = ti(feats)
let (fX, fLogits, fIdx) = dm(fix["Xn"], fix["t"], feats: feats,
    qLInit: io["Q_L_init"]!, cL0: io["C_L"]!, pLL: io["P_LL"]!, sI0: io["S_I"]!, zII0: io["Z_II"]!,
    attnIdx: fix["enc.indices"], dtIdx: fix["dt_indices"], caIdx: ca)
eval(fX, fLogits, fIdx)
report("full.X_L", fX, fix["dm.X_L"])
let fAgree = (fIdx .== fix["dm.sequence_indices_I"]).asType(.float32).mean().item(Float.self)
let fOK = fAgree == 1.0; allOK = allOK && fOK
print(String(format: "  [%@] %-22@  top1=%.1f%%", fOK ? "PASS" : "FAIL",
             "full.sequence_indices" as NSString, fAgree * 100))

// ---- create_attention_indices (geometry) ----
print("== create_attention_indices ==")
let ai = createAttentionIndices(feats, nKeys: 128, nSeq: 2, X: fix["Xn"])
eval(ai)
let aiAgree = (ai .== fix["enc.indices"]).asType(.float32).mean().item(Float.self)
let aiOK = aiAgree == 1.0; allOK = allOK && aiOK
print(String(format: "  [%@] %-22@  elementwise agree=%.2f%%", aiOK ? "PASS" : "FAIL",
             "attn_indices" as NSString, aiAgree * 100))

print(allOK ? "\nRESULT: ALL PASS" : "\nRESULT: FAILURES")
exit(allOK ? 0 : 1)
