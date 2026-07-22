"""Benchmark: de-novo binders against the FULL albumin structure (1AO6 chain A, 578 res),
docked at Sudlow site I (hotspots A245/248/250). Featurize once (Python featurizer, verified
vs AtomWorks), sample N designs on the Mac GPU (verified MLX sampler), collect stats + PDBs.
  python bench_full_binder.py [N=10] [steps=200] [binderLen=60] [batch=4]
batch>1 runs that many trajectories per forward pass (shared weights + atom-pair) — ~1.3x
throughput at batch=4 for full HSA; batch=8 regresses (peak memory > RAM). Note: batched RNG
differs from sequential, so designs are independent samples, not reproducible per-seed."""
import sys, time, json
from pathlib import Path
import numpy as np
import mlx.core as mx

mx.set_default_device(mx.gpu)
# Cap the MLX buffer cache. Measured ~2.3x faster than no cap (6.95 -> 2.95 s/step, full HSA):
# without a cap MLX hoards freed buffers up to the ~27 GB transient peak, and that resident
# bloat causes per-step allocation churn. The cap doesn't lower the peak, it keeps the process
# lean between steps. 4 GB is the knee (1/2/4 GB ~= 3.26/3.03/2.95 s/step).
try: mx.set_cache_limit(4 * 1024 ** 3)
except Exception: pass
import rfd3_mlx as R
from featurizer import parse_pdb, featurize_binder
from sampler import Sampler

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 200
BLEN = int(sys.argv[3]) if len(sys.argv) > 3 else 60
# batch>1 helps only SMALL targets; for full HSA it amplifies the transient and is slower (D=1 wins).
BATCH = int(sys.argv[4]) if len(sys.argv) > 4 else 1
PREC = sys.argv[5] if len(sys.argv) > 5 else "bf16"   # fp32 | int8 | bf16
H = Path(__file__).resolve().parent.parent
# separate output dir per precision so runs don't clobber the fp32 baseline
out = H / "bench" / ("albumin_full_binders" + ("" if PREC == "fp32" else f"_{PREC}"))
out.mkdir(parents=True, exist_ok=True)

res = parse_pdb(str(H / "oracle/targets/1AO6.pdb"))
target = sorted([r for r in res if r["chain"] == "A" and "CA" in r["atoms"]], key=lambda r: r["resSeq"])
hot = [i for i, r in enumerate(target) if r["resSeq"] in (245, 248, 250)]
print(f"FULL albumin: {len(target)} residues, hotspots A245/248/250 -> idx {hot}, binderLen {BLEN}")
t0 = time.time()
feats, coord = featurize_binder(target, hot, BLEN)
I = feats["asym_id"].shape[0]; L = feats["atom_to_token_map"].shape[0]
print(f"featurized: {I} tokens, {L} atoms ({time.time()-t0:.1f}s)")

w = mx.load(str(H / "weights/rfd3_core.safetensors"))
if PREC == "int8":   w = R.quantize_weights(w, 8)
elif PREC == "bf16": w = R.to_bf16(w)
print(f"precision: {PREC} | batch: {BATCH}")
tok = feats["atom_to_token_map"].astype(int); asym = feats["asym_id"].astype(int)
isca = feats["is_ca"].astype(bool); motif = feats["is_motif_atom_with_fixed_coord"].astype(bool)
c0 = np.asarray(coord).reshape(L, 3)
ca_atom = {int(tok[a]): a for a in np.where(isca)[0]}
binder_tok = [t for t in range(I) if asym[t] == 0]
targ_tok = [t for t in range(I) if asym[t] == 1]
hot_tok = {BLEN + h for h in hot}
AA = "ARNDCQEGHILKMFPSTWYV"; AA3 = ["ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
    "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"]
names = np.asarray(feats["ref_atom_name_chars"]).reshape(L, 4, 64).argmax(-1)
atom_name = ["".join(chr(c + 32) for c in row if c > 0) for row in names]
REAL = {"N","CA","C","O","CB"}

chof = {0: "B", 1: "A"}; resnum = {}
for c in (0, 1):
    for n, t in enumerate([t for t in range(I) if asym[t] == c], 1): resnum[t] = n

def finalize(seed, X, seqI, sec):
    """Stats + PDB + checkpoint for one design (X:[L,3], seqI:[I])."""
    caxyz = {t: X[ca_atom[t]] for t in range(I)}
    bca = np.asarray([caxyz[t] for t in binder_tok]); tca = np.asarray([caxyz[t] for t in targ_tok])
    seg = np.linalg.norm(np.diff(bca, axis=0), axis=1)
    Dm = np.linalg.norm(bca[:, None] - tca[None], axis=-1)
    hca = np.asarray([caxyz[t] for t in targ_tok if t in hot_tok])
    row = dict(seed=int(seed), sec=float(sec), ca_mean=float(seg.mean()), ca_min=float(seg.min()),
               ca_max=float(seg.max()), pct_valid=float(((seg > 3.6) & (seg < 4.0)).mean() * 100),
               rg=float(np.sqrt(((bca - bca.mean(0)) ** 2).sum(1).mean())), iface=float(Dm.min()),
               c8=int((Dm < 8).sum()), c5=int((Dm < 5).sum()),
               hotmin=float(np.linalg.norm(bca[:, None] - hca[None], axis=-1).min()),
               drift=float(np.linalg.norm(X[motif] - c0[motif], axis=1).max()),
               seq="".join(AA[seqI[t]] if seqI[t] < 20 else "X" for t in binder_tok))
    print(f"seed {seed}: {sec:.0f}s | CA-CA {row['ca_mean']:.2f} ({row['pct_valid']:.0f}% valid) | "
          f"Rg {row['rg']:.1f} | iface {row['iface']:.2f}, <8A {row['c8']}, <5A {row['c5']} | "
          f"hotMin {row['hotmin']:.1f} | drift {row['drift']:.3f}", flush=True)
    lines, ser = [], 1
    for a in range(L):
        nm = atom_name[a]
        if nm not in REAL: continue
        t = int(tok[a]); rn = AA3[seqI[t]] if seqI[t] < 20 else "UNK"
        an = nm if len(nm) >= 4 else " " + nm.ljust(3)
        lines.append(f"ATOM  {ser:>5} {an:<4} {rn:>3} {chof[asym[t]]}{resnum[t]:>4}    "
                     f"{X[a,0]:8.3f}{X[a,1]:8.3f}{X[a,2]:8.3f}  1.00  0.00          {nm[0]:>2}"); ser += 1
    (out / f"binder_seed{seed:02d}.pdb").write_text("\n".join(lines + ["TER", "END"]) + "\n")
    (out / f"seed{seed:02d}.json").write_text(json.dumps(row, default=float))
    return row

rows = [None] * N
for start in range(0, N, BATCH):
    grp = list(range(start, min(start + BATCH, N)))
    todo = [s for s in grp if not (out / f"seed{s:02d}.json").exists()]
    for s in grp:                                    # load any already-finished designs
        ck = out / f"seed{s:02d}.json"
        if ck.exists() and rows[s] is None:
            rows[s] = json.loads(ck.read_text()); print(f"seed {s}: cached, skip", flush=True)
    if not todo:
        continue
    D = len(grp)                                     # batch the whole group in one forward
    ts = time.time()
    r = Sampler(w, num_timesteps=STEPS, n_recycle=2, seed=start).generate(feats, D=D, coord_to_be_noised=coord)
    mx.eval(r["X_L"], r["sequence_indices_I"]); sec = (time.time() - ts) / D
    X = np.asarray(r["X_L"]); seqI = np.asarray(r["sequence_indices_I"])
    for j, s in enumerate(grp):
        rows[s] = finalize(s, X[j], seqI[j], sec)
rows = [r for r in rows if r is not None]

def st(xs): xs = np.asarray(xs, float); return xs.mean(), xs.std()
print(f"\n==== SUMMARY (N={N}, full HSA {len(target)} res, {I} tokens, {L} atoms, {STEPS} steps) ====")
for label, key, fmt in [("time/design", "sec", "%.0f ± %.0f s"), ("binder CA-CA", "ca_mean", "%.2f ± %.2f A"),
    ("backbone valid", "pct_valid", "%.0f ± %.0f %%"), ("binder Rg", "rg", "%.1f ± %.1f A"),
    ("interface min", "iface", "%.2f ± %.2f A"), ("contacts <8A", "c8", "%.0f ± %.0f"),
    ("contacts <5A", "c5", "%.0f ± %.0f"), ("binder->hotspot", "hotmin", "%.1f ± %.1f A")]:
    m, s = st([r[key] for r in rows]); print(f"  {label:16s}: {fmt % (m, s)}")
print(f"  {'ms/step':16s}: {st([r['sec'] for r in rows])[0]/STEPS*1000:.0f}")
print(f"  {'target drift':16s}: max {max(r['drift'] for r in rows):.3f} A (fixed)")
csv = "seed,sec,ca_mean,ca_min,ca_max,pct_valid,rg,iface_min,contacts_8A,contacts_5A,hotspot_min,drift,binder_seq\n"
for r in rows:
    csv += (f"{r['seed']},{r['sec']:.1f},{r['ca_mean']:.3f},{r['ca_min']:.3f},{r['ca_max']:.3f},{r['pct_valid']:.1f},"
            f"{r['rg']:.2f},{r['iface']:.2f},{r['c8']},{r['c5']},{r['hotmin']:.2f},{r['drift']:.3f},{r['seq']}\n")
(out / "stats.csv").write_text(csv)
print(f"\nwrote {N} PDBs + stats.csv -> {out}")
