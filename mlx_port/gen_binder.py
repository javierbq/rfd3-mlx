"""Generate a de novo binder to the albumin-domain target (MLX), write a 2-chain PDB,
and sanity-check: target held fixed, binder backbone valid, binder docks to target."""
import numpy as np, mlx.core as mx
from pathlib import Path
from sampler import Sampler

mx.set_default_device(mx.gpu)
H = Path(__file__).resolve().parent.parent
z = {k: v for k, v in np.load(H / "oracle/oracle_albumin_binder.npz").items()}
feats = {k[6:]: z[k] for k in z if k.startswith("feats/")}
coord0 = z["coord_to_be_noised"]                      # [L,3] target coords, binder=0
w = mx.load(str(H / "weights/rfd3_core.safetensors"))

STEPS = 200
out = Sampler(w, num_timesteps=STEPS, n_recycle=2, seed=0).generate(
    feats, D=1, coord_to_be_noised=coord0, verbose=True)
mx.eval(out["X_L"])
X = np.asarray(out["X_L"])[0]                          # [L,3]
seq_idx = np.asarray(out["sequence_indices_I"])[0]     # [I]

L = X.shape[0]
tok = np.asarray(feats["atom_to_token_map"]).astype(int)
asym = np.asarray(feats["asym_id"]).astype(int)        # [I] 0=binder 1=target
is_motif = np.asarray(feats["is_motif_atom_with_fixed_coord"]).astype(bool)
is_ca = np.asarray(feats["is_ca"]).astype(bool)
names = np.asarray(feats["ref_atom_name_chars"]).reshape(L, 4, 64).argmax(-1)
atom_name = ["".join(chr(c + 32) for c in row).strip() for row in names]
REAL = {"N", "CA", "C", "O", "CB"}
AA3 = ["ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
       "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"]
CH = {0: "B", 1: "A"}                                   # binder chain B, target chain A

# --- sanity 1: target motif atoms held fixed ---
tgt = is_motif
c0f = np.asarray(coord0).reshape(L, 3)
drift = np.linalg.norm(X[tgt] - c0f[tgt], axis=1)
print(f"\ntarget motif atoms fixed? max drift = {drift.max():.4f} A (should be ~0)")

# --- sanity 2: binder backbone CA-CA ---
ca_tok = np.where(is_ca)[0]                             # atom index of each token's CA
ca_xyz = X[ca_tok]                                      # [I,3]
binder_tok = np.where(asym == 0)[0]
bca = ca_xyz[binder_tok]
dbb = np.linalg.norm(np.diff(bca, axis=0), axis=1)
print(f"binder CA-CA adjacent: mean {dbb.mean():.2f} A (min {dbb.min():.2f} max {dbb.max():.2f})  "
      f"[valid ~3.8]  binder len={len(binder_tok)}")

# --- sanity 3: docking — min binder-CA to target-CA distance ---
tca = ca_xyz[np.where(asym == 1)[0]]
inter = np.linalg.norm(bca[:, None, :] - tca[None, :, :], axis=-1)
print(f"binder<->target min CA-CA = {inter.min():.2f} A  (contacts <8A: {(inter<8).sum()})")

# --- write PDB (chain A = target, chain B = binder), per-chain residue numbering ---
resname = [AA3[i] if i < 20 else "UNK" for i in seq_idx]
resnum = np.zeros(len(asym), dtype=int)
for c in (0, 1):
    idx = np.where(asym == c)[0]
    resnum[idx] = np.arange(1, len(idx) + 1)
lines, serial = [], 1
for a in range(L):
    nm = atom_name[a]
    if nm not in REAL:
        continue
    r = tok[a]; x, y, zz = X[a]
    an = nm if len(nm) >= 4 else " " + nm.ljust(3)
    lines.append(f"ATOM  {serial:>5} {an:<4} {resname[r]:>3} {CH[asym[r]]}{resnum[r]:>4}    "
                 f"{x:8.3f}{y:8.3f}{zz:8.3f}  1.00  0.00          {nm[0]:>2}")
    serial += 1
lines += ["TER", "END"]
pdb = "\n".join(lines) + "\n"
p = H / "albumin_binder.pdb"
p.write_text(pdb)
print(f"\nwrote {serial-1} atoms -> {p}")
bseq = "".join("ARNDCQEGHILKMFPSTWYV"[i] if i < 20 else "X" for i in seq_idx[binder_tok])
print("binder seq:", bseq)
