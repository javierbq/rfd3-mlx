#!/usr/bin/env python
"""
FAIR per-step NN-compute benchmark for the PyTorch reference (device = mps/cpu).
Times ONLY the denoiser network: 200 x diffusion_module.forward (n_recycle=2), with
attention indices CACHED (create_attention_indices patched to compute once) and NO
sampler/host overhead (no per-step .cpu() entropy, no nan-scans, no atom-array build).
This matches the MLX `nn_only` harness exactly, so the ratio is a clean backend compare.

  python bench_fair_torch.py --device mps --steps 200 --recycle 2
"""
import argparse, os, time
from pathlib import Path
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import torch
import foundry.inference_engines.base as base_mod

AP = argparse.ArgumentParser()
AP.add_argument("--device", default="mps", choices=["mps", "cpu"])
AP.add_argument("--steps", type=int, default=200)
AP.add_argument("--recycle", type=int, default=2)
args = AP.parse_args()
DEV = args.device


def _force(cfg):
    cfg.trainer.accelerator = DEV; cfg.trainer.devices_per_node = 1; cfg.trainer.num_nodes = 1
    if hasattr(cfg.trainer, "precision"): cfg.trainer.precision = "32-true"
    return cfg
base_mod.set_accelerator_based_on_availability = _force

# --- cache create_attention_indices: compute once per shape, then reuse (0 extra cost) ---
import rfd3.model.layers.block_utils as _bu
_orig = _bu.create_attention_indices
_cache = {}
def _cached(*a, **k):
    X = k.get("X_L"); tok = k.get("tok_idx")
    key = (None if X is None else tuple(X.shape), None if tok is None else int(tok.shape[0]), k.get("n_attn_keys"))
    if key not in _cache:
        _cache[key] = _orig(*a, **k)
    return _cache[key]
_bu.create_attention_indices = _cached
import rfd3.model.RFD3_diffusion_module as _dm_mod
_dm_mod.create_attention_indices = _cached
import rfd3.model.layers.blocks as _blk
if hasattr(_blk, "create_attention_indices"):
    _blk.create_attention_indices = _cached

import rfd3  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from rfd3.engine import RFD3InferenceConfig, RFD3InferenceEngine  # noqa: E402

RES = {}


def sync():
    if DEV == "mps": torch.mps.synchronize()


class B(RFD3InferenceEngine):
    def _model_forward(self, ex):
        m = self.trainer.state["model"]
        core = m
        while not hasattr(core, "diffusion_module"):
            core = getattr(core, "module", None) or getattr(core, "model")
        dev = next(core.parameters()).device
        f = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ex["feats"].items()}
        Xn = (ex["coord_atom_lvl_to_be_noised"] + ex["noise"]).to(dev)
        L = Xn.shape[1]
        with torch.no_grad():
            init = core.token_initializer(f)
            t_hat = torch.full((1,), 10.0, device=dev)
            call = lambda: core.diffusion_module(X_noisy_L=Xn, t=t_hat, f=f,
                                                 n_recycle=args.recycle, **init)
            call(); sync()                              # warmup (+ populates index cache)
            t0 = time.time()
            for _ in range(args.steps):
                call()
            sync()
            RES["t"] = time.time() - t0
        return []


def main():
    here = Path(__file__).parent
    ckpt = (here / "checkpoints" / "rfd3_latest.ckpt").resolve()
    ip = here / "oracle" / "input_uncond50.json"
    ip.write_text('{"uncond50": {"length": "50"}}')
    torch.manual_seed(0)
    cfgdir = os.path.join(os.path.dirname(rfd3.__file__), "configs")
    with initialize_config_dir(version_base="1.3", config_dir=cfgdir):
        cfg = compose(config_name="inference", overrides=[
            f"ckpt_path={ckpt}", "diffusion_batch_size=1", "seed=0",
            "skip_existing=False", "verbose=False", "prevalidate_inputs=False"])
    cd = OmegaConf.to_container(cfg, resolve=True)
    init_cfg = {k: v for k, v in cd.items() if k not in {"inputs", "n_batches", "out_dir", "_target_"}}
    B(**RFD3InferenceConfig(**init_cfg)).run(inputs=str(ip), out_dir=str(here / "oracle" / "bench_out"), n_batches=1)
    t = RES["t"]
    print(f"\n=== FAIR PyTorch [{DEV}] nn-only: {args.steps} diffusion_module fwd x {args.recycle} recycle, 50-res ===")
    print(f"per-design: {t:.2f}s  ({t/args.steps*1000:.1f} ms/step)  [indices cached, no sampler/host overhead]")


if __name__ == "__main__":
    main()
