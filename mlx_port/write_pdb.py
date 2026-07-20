"""Write the MLX-generated RFD3 structure to a PDB file.
Regenerates deterministically (seed 0), decodes atom names from feats
(chr(idx+32)), residue names from the generated sequence, filters to valid atoms."""
import numpy as np, mlx.core as mx
from pathlib import Path
from sampler import Sampler

mx.set_default_device(mx.gpu)
H = Path(__file__).resolve().parent.parent
z = {k: v for k, v in np.load(H / "oracle/oracle_uncond50.npz").items()}
feats = {k[6:]: z[k] for k in z if k.startswith("feats/")}
w = mx.load(str(H / "weights/rfd3_core.safetensors"))

out = Sampler(w, num_timesteps=200, n_recycle=2, seed=0).generate(feats, D=1)
mx.eval(out["X_L"])
X = np.asarray(out["X_L"])[0]                       # [700,3]
seq_idx = np.asarray(out["sequence_indices_I"])[0]  # [50]

# decode atom names: [700,4] char indices -> chr(idx+32)
names = np.asarray(feats["ref_atom_name_chars"]).reshape(700, 4, 64).argmax(-1)
atom_name = ["".join(chr(c + 32) for c in row).strip() for row in names]
tok_idx = np.asarray(feats["atom_to_token_map"]).astype(int)
# real atoms are N,CA,C,O,CB; slots 5-13 are RFD3 virtual atoms (V0-V8) -> drop.
REAL = {"N", "CA", "C", "O", "CB"}

AA3 = ["ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
       "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"]
resname = [AA3[i] if i < 20 else "UNK" for i in seq_idx]

lines, serial = [], 1
for a in range(700):
    nm = atom_name[a]
    if nm not in REAL:
        continue
    res = tok_idx[a]
    x, y, z_ = X[a]
    elem = nm[0]
    an = nm if len(nm) >= 4 else " " + nm.ljust(3)   # PDB name column padding
    lines.append(
        f"ATOM  {serial:>5} {an:<4} {resname[res]:>3} A{res+1:>4}    "
        f"{x:8.3f}{y:8.3f}{z_:8.3f}  1.00  0.00          {elem:>2}")
    serial += 1
lines.append("TER")
lines.append("END")

pdb = "\n".join(lines) + "\n"
for p in [H / "notes/assets/1/generated_structure.pdb",
          H / "generated_structure.pdb"]:
    p.write_text(pdb)
print(f"wrote {serial-1} atoms, {len(resname)} residues")
print("seq:", "".join("ARNDCQEGHILKMFPSTWYV"[i] if i < 20 else "X" for i in seq_idx))
# quick geometry sanity
ca = X[np.asarray(feats["is_ca"]).astype(bool)]
d = np.linalg.norm(np.diff(ca, axis=0), axis=1)
print(f"CA-CA adjacent: mean {d.mean():.2f} A (min {d.min():.2f} max {d.max():.2f})")
print("file:", H / "generated_structure.pdb")
