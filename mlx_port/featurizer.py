"""RFD3 protein-binder featurizer in Python/NumPy — a direct port of the verified Swift
Featurizer.swift + PDBParse.swift. Turns a protein PDB target + de-novo binder spec into the
RFD3 feature tensors (all-protein subset; reference-conformer machinery bypassed). Verified
feat-by-feat against the real AtomWorks pipeline via the bundled IIA fixture (see bench_full_binder)."""
import numpy as np

STD_AA3 = {"ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
           "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"}
_ORDER = ["ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
          "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"]
RESTYPE_IDX = {a: i for i, a in enumerate(_ORDER)}
BINDER_GAP = 31
BINDER_SLOTS = ["N","CA","C","O","CB","V0","V1","V2","V3","V4","V5","V6","V7","V8"]
_BB = [("N","N"),("CA","CA"),("C","C"),("O","O")]


def _t(cb, side):
    return _BB + ([("CB","CB")] if cb else []) + side


# atom14 dense scheme: (pdb atom name, generic slot) in CCD order. Gaps intrinsic to the scheme.
DENSE = {
    "ALA": _t(True, []),
    "ARG": _t(True, [("CG","V0"),("CD","V1"),("NE","V2"),("CZ","V3"),("NH1","V4"),("NH2","V5")]),
    "ASN": _t(True, [("CG","V0"),("OD1","V1"),("ND2","V2")]),
    "ASP": _t(True, [("CG","V0"),("OD1","V1"),("OD2","V3")]),
    "CYS": _t(True, [("SG","V1")]),
    "GLN": _t(True, [("CG","V0"),("CD","V1"),("OE1","V2"),("NE2","V3")]),
    "GLU": _t(True, [("CG","V0"),("CD","V1"),("OE1","V2"),("OE2","V4")]),
    "GLY": _t(False, []),
    "HIS": _t(True, [("CG","V0"),("ND1","V1"),("CD2","V2"),("CE1","V3"),("NE2","V4")]),
    "ILE": _t(True, [("CG1","V0"),("CG2","V1"),("CD1","V2")]),
    "LEU": _t(True, [("CG","V0"),("CD1","V1"),("CD2","V2")]),
    "LYS": _t(True, [("CG","V0"),("CD","V1"),("CE","V2"),("NZ","V3")]),
    "MET": _t(True, [("CG","V0"),("SD","V1"),("CE","V2")]),
    "PHE": _t(True, [("CG","V0"),("CD1","V1"),("CD2","V2"),("CE1","V3"),("CE2","V4"),("CZ","V5")]),
    "PRO": _t(True, [("CG","V0"),("CD","V1")]),
    "SER": _t(True, [("OG","V0")]),
    "THR": _t(True, [("OG1","V0"),("CG2","V1")]),
    "TRP": _t(True, [("CG","V0"),("CD1","V1"),("CD2","V2"),("NE1","V3"),("CE2","V4"),("CE3","V5"),("CZ2","V6"),("CZ3","V7"),("CH2","V8")]),
    "TYR": _t(True, [("CG","V0"),("CD1","V1"),("CD2","V2"),("CE1","V3"),("CE2","V4"),("CZ","V5"),("OH","V6")]),
    "VAL": _t(True, [("CG1","V0"),("CG2","V1")]),
}


def parse_pdb(path):
    """ATOM records -> [ {chain,resSeq,resName,atoms:{name:xyz}} ] (standard AAs, first altloc/model)."""
    out, cur = [], None
    for line in open(path):
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM"):
            continue
        alt = line[16]
        if alt not in (" ", "A"):
            continue
        resn = line[17:20].strip()
        if resn not in STD_AA3:
            continue
        ch = line[21]
        rs = int(line[22:26])
        name = line[12:16].strip()
        xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        key = (ch, rs, resn)
        if key != cur:
            out.append({"chain": ch, "resSeq": rs, "resName": resn, "atoms": {}})
            cur = key
        out[-1]["atoms"].setdefault(name, xyz)
    return out


def _enc_name(name):
    idx = [0, 0, 0, 0]
    for i, c in enumerate(name[:4]):
        idx[i] = max(0, min(63, ord(c) - 32))
    return idx


def featurize_binder(target, hotspots, binder_len):
    """target: list of parsed residues (contiguous, one chain). hotspots: indices into target.
    Returns (feats dict of np arrays, coord_to_be_noised [1,L,3])."""
    hot = set(hotspots)
    toks = []  # each: (restype, is_target, is_hot, slots[], coords[])
    for _ in range(binder_len):
        toks.append((BINDER_GAP, False, False, list(BINDER_SLOTS), [(0.0, 0.0, 0.0)] * 14))
    for ti, res in enumerate(target):
        tmpl = DENSE.get(res["resName"]); ri = RESTYPE_IDX.get(res["resName"])
        if tmpl is None or ri is None:
            continue
        slots, coords = [], []
        for real, slot in tmpl:
            if real in res["atoms"]:
                slots.append(slot); coords.append(res["atoms"][real])
        toks.append((ri, True, ti in hot, slots, coords))

    # origin: infer_ori_from_hotspots (hotspot COM + 10A along core->hotspot normal)
    hot_atoms = [c for t in toks if t[2] for c in t[4]]
    tgt_atoms = [c for t in toks if t[1] for c in t[4]]
    def mean(v):
        a = np.asarray(v, dtype=np.float64); return a.mean(0) if len(a) else np.zeros(3)
    origin = mean(tgt_atoms)
    if hot_atoms:
        hcom = mean(hot_atoms)
        ta = np.asarray(tgt_atoms); d = np.linalg.norm(ta[:, None] - np.asarray(hot_atoms)[None], axis=-1)
        near = ta[(d <= 12.0).any(axis=1)]
        ncom = near.mean(0) if len(near) else mean(tgt_atoms)
        v = hcom - ncom; n = np.linalg.norm(v)
        if n > 1e-6:
            v = v / n
        origin = hcom + 10.0 * v

    I = len(toks); L = sum(len(t[3]) for t in toks)
    restype = np.zeros((I, 32), np.int32); motif_tt = np.zeros((I, 3), np.int32)
    ref_plddt = np.zeros(I, np.int32); asym = np.zeros(I, np.int32); entity = np.zeros(I, np.int32)
    res_idx = np.zeros(I, np.int32); tok_idx = np.zeros(I, np.int32); tok_fixed = np.zeros(I, np.int32)
    a2t = np.zeros(L, np.int32); space_uid = np.zeros(L, np.int32); is_ca = np.zeros(L, np.int32)
    name_oh = np.zeros((L, 256), np.float32); elem_oh = np.zeros((L, 128), np.float32)
    motif_atom = np.zeros(L, np.int32); hotspot = np.zeros((L, 1), np.float32); motif_pos = np.zeros((L, 3), np.float32)
    tgt_n, ai = 0, 0
    for t, (rt, is_t, is_h, slots, coords) in enumerate(toks):
        restype[t, rt] = 1
        motif_tt[t, 1 if is_t else 0] = 1
        ref_plddt[t] = 0 if is_t else 1
        asym[t] = 1 if is_t else 0; entity[t] = 1 if is_t else 0
        tok_idx[t] = t; tok_fixed[t] = 1 if is_t else 0
        if is_t:
            res_idx[t] = tgt_n; tgt_n += 1
        else:
            res_idx[t] = t
        for si, slot in enumerate(slots):
            a2t[ai] = t; space_uid[ai] = t
            is_ca[ai] = 1 if slot == "CA" else 0
            elem_oh[ai, 0] = 1
            for ci, ch in enumerate(_enc_name(slot)):
                name_oh[ai, ci * 64 + ch] = 1
            if is_t:
                motif_atom[ai] = 1; hotspot[ai, 0] = 1.0 if is_h else 0.0
                c = coords[si]
                motif_pos[ai] = (c[0] - origin[0], c[1] - origin[1], c[2] - origin[2])
            ai += 1

    feats = {
        "restype": restype, "ref_motif_token_type": motif_tt, "ref_plddt": ref_plddt,
        "is_non_loopy": np.zeros((I, 1), np.float32), "asym_id": asym, "entity_id": entity,
        "sym_id": np.zeros(I, np.int32), "residue_index": res_idx, "token_index": tok_idx,
        "is_motif_token_with_fully_fixed_coord": tok_fixed, "is_motif_token_unindexed": np.zeros(I, np.int32),
        "token_bonds": np.zeros((I, I), np.float32), "unindexing_pair_mask": np.zeros((I, I), np.int32),
        "atom_to_token_map": a2t, "ref_space_uid": space_uid, "is_ca": is_ca,
        "ref_atom_name_chars": name_oh, "ref_element": elem_oh, "ref_charge": np.zeros(L, np.int32),
        "ref_mask": np.zeros(L, np.int32), "ref_pos": np.zeros((L, 3), np.float32),
        "ref_is_motif_atom_with_fixed_coord": motif_atom, "is_motif_atom_with_fixed_coord": motif_atom,
        "is_motif_atom_with_fixed_seq": motif_atom, "ref_is_motif_atom_unindexed": np.zeros(L, np.int32),
        "is_motif_atom_unindexed": np.zeros(L, np.int32), "has_zero_occupancy": np.zeros(L, np.int32),
        "ref_atomwise_rasa": np.zeros((L, 3), np.int32), "active_donor": np.zeros(L, np.int32),
        "active_acceptor": np.zeros(L, np.int32), "is_atom_level_hotspot": hotspot, "motif_pos": motif_pos,
    }
    return feats, motif_pos.reshape(1, L, 3).copy()


def select_compact_target(residues, target_len=95, n_hot=3):
    """Most compact ~target_len-residue window (min Rg) of one chain + a surface hotspot patch."""
    by_chain = {}
    for r in residues:
        if "CA" in r["atoms"]:
            by_chain.setdefault(r["chain"], []).append(r)
    best = None
    for ch, res in by_chain.items():
        res = sorted(res, key=lambda r: r["resSeq"]); W = min(target_len, len(res))
        if W < 20:
            continue
        for s in range(len(res) - W + 1):
            win = res[s:s + W]; ca = np.asarray([win[i]["atoms"]["CA"] for i in range(W)])
            rg = np.sqrt(((ca - ca.mean(0)) ** 2).sum(1).mean())
            if best is None or rg < best[0]:
                best = (rg, win, ch)
    _, win, ch = best
    ca = np.asarray([r["atoms"]["CA"] for r in win]); com = ca.mean(0)
    dist = np.linalg.norm(ca - com, axis=1); thr = np.percentile(dist, 60)
    surf = [i for i in range(len(win)) if dist[i] > thr]
    seed = int(np.argmax(dist)); patch = []
    for i in sorted(surf, key=lambda i: np.linalg.norm(ca[i] - ca[seed])):
        if all(np.linalg.norm(ca[i] - ca[p]) > 5 for p in patch):
            patch.append(i)
        if len(patch) == n_hot:
            break
    return win, patch, ch
