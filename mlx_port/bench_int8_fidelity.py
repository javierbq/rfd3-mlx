"""int8-vs-fp32 per-step denoiser fidelity on SHADOW weights (the M2 'lossless' metric, redone
on the correct weight set). Same noised input into both precisions at several noise levels;
report coord RMSD (A) + sequence-argmax agreement. Deterministic (no sampling)."""
import numpy as np, mlx.core as mx
mx.set_default_device(mx.gpu); mx.set_cache_limit(4*1024**3)
import rfd3_mlx as R
from featurizer import parse_pdb, featurize_binder
from geom import create_attention_indices_mlx
from token_init import TokenInitializer
from sampler import edm_noise_schedule
from pathlib import Path
H=Path("/Users/jcastellanos/repos/rfd3-ios")
res=parse_pdb(str(H/"oracle/targets/1AO6.pdb"))
tgt=sorted([r for r in res if r["chain"]=="A" and "CA" in r["atoms"]],key=lambda r:r["resSeq"])
hot=[i for i,r in enumerate(tgt) if r["resSeq"] in (245,248,250)]
feats,coord=featurize_binder(tgt,hot,60)
L=feats["atom_to_token_map"].shape[0]
W=mx.load(str(H/"weights/rfd3_core.safetensors"))
def build(w):
    return TokenInitializer(w,"token_initializer",n_pairformer=2,n_head=16), R.DiffusionModule(w,sigma_data=16,n_recycle=2,n_head_atom=4)
ti32,dm32=build(dict(W)); W8=R.quantize_weights(W,8); ti8,dm8=build(W8)
io32=ti32(feats); io8=ti8(feats)
keep=mx.array((1-feats["is_motif_atom_with_fixed_coord"]).astype("float32"))[None,:,None]
sched=edm_noise_schedule(200)
print("weight_set: shadow | int8 vs fp32 denoiser fidelity, full HSA (638 tok)")
print(f"{'t_hat':>8} {'coordRMSD(A)':>12} {'seqAgree%':>10}")
for ti_ in (5,60,120,180):
    t_hat=float(sched[ti_]); mx.random.seed(0)
    Xn=mx.array(coord)+t_hat*mx.random.normal((1,L,3))*keep
    idx=create_attention_indices_mlx(feats,128,2,Xn); tv=mx.array([t_hat],dtype=mx.float32)
    o32=dm32(Xn,tv,feats,io32,idx,None); o8=dm8(Xn,tv,feats,io8,idx,None)
    mx.eval(o32["X_L"],o8["X_L"],o32["sequence_indices_I"],o8["sequence_indices_I"])
    d=np.asarray(o32["X_L"])[0]-np.asarray(o8["X_L"])[0]
    rmsd=float(np.sqrt((d**2).sum(-1).mean()))
    s32=np.asarray(o32["sequence_indices_I"])[0]; s8=np.asarray(o8["sequence_indices_I"])[0]
    print(f"{t_hat:8.2f} {rmsd:12.4f} {(s32==s8).mean()*100:10.1f}", flush=True)
