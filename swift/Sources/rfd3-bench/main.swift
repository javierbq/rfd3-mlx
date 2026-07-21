import Foundation
import MLX
import RFD3Core

// Benchmark: de-novo binders against the FULL albumin structure (1AO6 chain A, 578 res),
// docked at Sudlow site I (hotspots A245/248/250). Featurize once, sample N designs (seeds
// 0..N-1), collect backbone/interface/timing stats, write PDBs + a CSV.
//   ./rfd3-bench <repo_dir> [N=10] [steps=200] [binderLen=60]     (run the binary on GPU)
let args = CommandLine.arguments
let repo = args.count > 1 ? args[1] : ".."
let N = args.count > 2 ? Int(args[2])! : 10
let steps = args.count > 3 ? Int(args[3])! : 200
let binderLen = args.count > 4 ? Int(args[4])! : 60
let base = URL(fileURLWithPath: repo)
let outDir = base.appendingPathComponent("bench/albumin_full_binders")
try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
// "export" mode: featurize on CPU (no metallib needed) and dump feats for the Python MLX
// sampler (which runs on the Mac GPU with its own bundled metallib). Sampling in-CLI needs a
// macOS mlx.metallib that `swift build` doesn't always emit, so we sample from Python instead.
let exportOnly = args.contains("export")
Device.setDefault(device: exportOnly ? Device.cpu : Device.gpu)

func vlen(_ a: (Float,Float,Float)) -> Float { (a.0*a.0+a.1*a.1+a.2*a.2).squareRoot() }
func sub(_ a: (Float,Float,Float), _ b: (Float,Float,Float)) -> (Float,Float,Float) { (a.0-b.0,a.1-b.1,a.2-b.2) }

let w = try Weights(contentsOf: base.appendingPathComponent("weights/rfd3_core.safetensors"))
let pdb = try String(contentsOf: base.appendingPathComponent("oracle/targets/1AO6.pdb"), encoding: .utf8)
let allRes = PDBParse.residues(from: pdb)
let target = allRes.filter { $0.chain == "A" && $0.ca != nil }.sorted { $0.resSeq < $1.resSeq }
let hot = [245, 248, 250].compactMap { rs in target.firstIndex { $0.resSeq == rs } }
print("FULL albumin target: \(target.count) residues, hotspots A245/248/250 -> idx \(hot), binderLen \(binderLen)")

let tf0 = Date()
let fs = Featurizer.binderDesign(target: target, hotspots: hot, binderLen: binderLen)
eval(fs.feats["atom_to_token_map"]!, fs.coordToBeNoised)
let I = fs.feats["asym_id"]!.dim(0), L = fs.feats["atom_to_token_map"]!.dim(0)
print(String(format: "featurized: %d tokens, %d atoms  (%.1fs)", I, L, Date().timeIntervalSince(tf0)))

if exportOnly {
    var out: [String: MLXArray] = [:]
    for (k, v) in fs.feats { out["feats." + k] = v }
    out["coord_to_be_noised"] = fs.coordToBeNoised
    let u = base.appendingPathComponent("weights/albumin_full.safetensors")
    try save(arrays: out, url: u)
    print("exported \(out.count) arrays -> \(u.path)")
    exit(0)
}

let asym = fs.feats["asym_id"]!.asArray(Int32.self)
let tok = fs.feats["atom_to_token_map"]!.asArray(Int32.self)
let isca = fs.feats["is_ca"]!.asArray(Int32.self)
let motif = fs.feats["is_motif_atom_with_fixed_coord"]!.asArray(Int32.self)
let coord0 = fs.coordToBeNoised.reshaped([L, 3]).asArray(Float.self)
let caAtomIdx = (0..<L).filter { isca[$0] != 0 }                    // one CA atom per token
let binderTok = (0..<I).filter { asym[$0] == 0 }, targTok = (0..<I).filter { asym[$0] == 1 }
let hotTok = Set(hot.map { binderLen + $0 })                        // hotspot token indices (target)

struct Row { let seed: Int, sec: Double, caMean: Float, caMin: Float, caMax: Float, pctValid: Float,
             rg: Float, ifaceMin: Float, c8: Int, c5: Int, hotMin: Float, drift: Float, seq: String }
var rows: [Row] = []
let AA = Array("ARNDCQEGHILKMFPSTWYV")

for seed in 0..<N {
    let t0 = Date()
    let r = Sampler(w, numTimesteps: steps, nRecycle: 2, seed: UInt64(seed))
        .generate(fs.feats, coordToBeNoised: fs.coordToBeNoised)
    eval(r.X, r.idx)
    let sec = Date().timeIntervalSince(t0)
    let X = r.X[0].asArray(Float.self)
    let seqI = r.idx[0].asArray(Int32.self)
    func ca(_ t: Int) -> (Float,Float,Float) { let a = caAtomIdx.first { tok[$0] == Int32(t) }!; return (X[a*3],X[a*3+1],X[a*3+2]) }
    let bca = binderTok.map(ca), tca = targTok.map(ca)
    // backbone
    var seg: [Float] = []
    for k in 1..<bca.count { seg.append(vlen(sub(bca[k], bca[k-1]))) }
    let caMean = seg.reduce(0,+)/Float(seg.count)
    let pctValid = Float(seg.filter { $0 > 3.6 && $0 < 4.0 }.count) / Float(seg.count) * 100
    // Rg of binder
    let n = Float(bca.count); let com = (bca.reduce(0){$0+$1.0}/n, bca.reduce(0){$0+$1.1}/n, bca.reduce(0){$0+$1.2}/n)
    let rg = (bca.reduce(Float(0)){ $0 + vlen(sub($1,com))*vlen(sub($1,com)) }/n).squareRoot()
    // interface
    var ifaceMin = Float.greatestFiniteMagnitude, c8 = 0, c5 = 0
    for b in bca { for t in tca { let d = vlen(sub(b,t)); ifaceMin = min(ifaceMin,d); if d<8 {c8+=1}; if d<5 {c5+=1} } }
    // hotspot engagement
    let hca = targTok.enumerated().filter { hotTok.contains($0.element) }.map { tca[$0.offset] }
    var hotMin = Float.greatestFiniteMagnitude
    for b in bca { for h in hca { hotMin = min(hotMin, vlen(sub(b,h))) } }
    // target fixed sanity
    var drift: Float = 0
    for a in 0..<L where motif[a] != 0 { drift = max(drift, vlen((X[a*3]-coord0[a*3], X[a*3+1]-coord0[a*3+1], X[a*3+2]-coord0[a*3+2]))) }
    let bseq = String(binderTok.map { seqI[$0] < 20 ? AA[Int(seqI[$0])] : "X" })
    let row = Row(seed: seed, sec: sec, caMean: caMean, caMin: seg.min()!, caMax: seg.max()!, pctValid: pctValid,
                  rg: rg, ifaceMin: ifaceMin, c8: c8, c5: c5, hotMin: hotMin, drift: drift, seq: bseq)
    rows.append(row)
    print(String(format: "seed %d: %.0fs | CA-CA %.2f (%.0f%% valid) | Rg %.1f | iface min %.2f, <8Å %d, <5Å %d | hotMin %.1f | drift %.3f",
                 seed, sec, caMean, pctValid, rg, ifaceMin, c8, c5, hotMin, drift))
    // write PDB (chain A target, chain B binder)
    let names = argMax(fs.feats["ref_atom_name_chars"]!.reshaped([L,4,64]), axis: -1).asArray(Int32.self)
    let aa3 = ["ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE","LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"]
    let real: Set<String> = ["N","CA","C","O","CB"]; let chOf: [Int32:String] = [0:"B",1:"A"]
    var resNum = [Int](repeating:0,count:I); for c in Set(asym).sorted() { var m=1; for i in 0..<I where asym[i]==c {resNum[i]=m;m+=1} }
    var lines:[String]=[]; var ser=1
    for a in 0..<L {
        let nm = String((0..<4).compactMap { c -> Character? in let ci=Int(names[a*4+c]); return ci>0 ? Character(UnicodeScalar(ci+32)!) : nil })
        if !real.contains(nm) { continue }
        let res=Int(tok[a]); let rn = seqI[res]<20 ? aa3[Int(seqI[res])] : "UNK"
        let an = nm.count>=4 ? nm : " "+nm.padding(toLength:3,withPad:" ",startingAt:0)
        func pad(_ s:String,_ n:Int)->String { s.count>=n ? s : String(repeating:" ",count:n-s.count)+s }
        lines.append("ATOM  \(pad(String(ser),5)) \(an) \(pad(rn,3)) \(chOf[asym[res]]!)\(pad(String(resNum[res]),4))    "
            + String(format:"%8.3f%8.3f%8.3f",X[a*3],X[a*3+1],X[a*3+2]) + "  1.00  0.00          "+pad(String(nm.first!),2)); ser+=1
    }
    lines += ["TER","END"]
    try? (lines.joined(separator:"\n")+"\n").write(to: outDir.appendingPathComponent(String(format:"binder_seed%02d.pdb",seed)), atomically:true, encoding:.utf8)
}

func stat(_ xs: [Float]) -> (Float,Float) { let m = xs.reduce(0,+)/Float(xs.count)
    return (m, (xs.reduce(Float(0)){$0+($1-m)*($1-m)}/Float(xs.count)).squareRoot()) }
print("\n==== SUMMARY (N=\(N), full HSA target \(target.count) res, \(I) tokens, \(L) atoms) ====")
let (tm,ts)=stat(rows.map{Float($0.sec)}); print(String(format:"time/design:    %.0f ± %.0f s   (%.1f ms/step)", tm, ts, Double(tm)/Double(steps)*1000))
let (cm,cs)=stat(rows.map{$0.caMean}); print(String(format:"binder CA-CA:   %.2f ± %.2f Å", cm, cs))
let (vm,vs)=stat(rows.map{$0.pctValid}); print(String(format:"backbone valid: %.0f ± %.0f %%", vm, vs))
let (rm,rs)=stat(rows.map{$0.rg}); print(String(format:"binder Rg:      %.1f ± %.1f Å (compact ~11-14)", rm, rs))
let (im,isd)=stat(rows.map{$0.ifaceMin}); print(String(format:"interface min:  %.2f ± %.2f Å", im, isd))
let (e8m,e8s)=stat(rows.map{Float($0.c8)}); print(String(format:"contacts <8Å:   %.0f ± %.0f", e8m, e8s))
let (hm,hs)=stat(rows.map{$0.hotMin}); print(String(format:"binder→hotspot: %.1f ± %.1f Å (engages Sudlow I)", hm, hs))
print(String(format:"target drift:   max %.3f Å (fixed, sanity)", rows.map{$0.drift}.max()!))

// CSV
var csv = "seed,sec,ca_mean,ca_min,ca_max,pct_valid,rg,iface_min,contacts_8A,contacts_5A,hotspot_min,drift,binder_seq\n"
for r in rows { csv += "\(r.seed),\(String(format:"%.1f",r.sec)),\(String(format:"%.3f",r.caMean)),\(String(format:"%.3f",r.caMin)),\(String(format:"%.3f",r.caMax)),\(String(format:"%.1f",r.pctValid)),\(String(format:"%.2f",r.rg)),\(String(format:"%.2f",r.ifaceMin)),\(r.c8),\(r.c5),\(String(format:"%.2f",r.hotMin)),\(String(format:"%.3f",r.drift)),\(r.seq)\n" }
try? csv.write(to: outDir.appendingPathComponent("stats.csv"), atomically: true, encoding: .utf8)
print("\nwrote \(N) PDBs + stats.csv -> \(outDir.path)")
