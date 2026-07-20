#!/usr/bin/env python
"""
Benchmark the RFD3 diffusion rollout wall-clock for the PyTorch reference on a
chosen device (mps / cpu). Times ONLY the sampler rollout (validation_step),
after a warmup, excluding model load + featurization. Same problem as the MLX
port: 50-res unconditional monomer, num_timesteps, n_recycle from flags.

  python bench_runtime.py --device mps --timesteps 200 --recycle 2 --reps 3
"""
import argparse, os, time
from pathlib import Path
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import torch
import foundry.inference_engines.base as base_mod

AP = argparse.ArgumentParser()
AP.add_argument("--device", default="mps", choices=["mps", "cpu"])
AP.add_argument("--timesteps", type=int, default=200)
AP.add_argument("--recycle", type=int, default=2)
AP.add_argument("--reps", type=int, default=3)
args = AP.parse_args()

DEV = args.device


def _force_dev(cfg):
    cfg.trainer.accelerator = DEV
    cfg.trainer.devices_per_node = 1
    cfg.trainer.num_nodes = 1
    if hasattr(cfg.trainer, "precision"):
        cfg.trainer.precision = "32-true"
    return cfg


base_mod.set_accelerator_based_on_availability = _force_dev

import rfd3  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from rfd3.engine import RFD3InferenceConfig, RFD3InferenceEngine  # noqa: E402

TIMES = []


def sync():
    if DEV == "mps":
        torch.mps.synchronize()


class BenchEngine(RFD3InferenceEngine):
    def _model_forward(self, pipeline_output):
        model = self.trainer.state["model"]
        # warmup (compiles / lazy-inits kernels)
        with torch.no_grad():
            self.trainer.validation_step(batch=pipeline_output, batch_idx=0, compute_metrics=False)
        sync()
        for _ in range(args.reps):
            t0 = time.time()
            with torch.no_grad():
                self.trainer.validation_step(batch=pipeline_output, batch_idx=0, compute_metrics=False)
            sync()
            TIMES.append(time.time() - t0)
        return []


def main():
    here = Path(__file__).parent
    ckpt = (here / "checkpoints" / "rfd3_latest.ckpt").resolve()
    inputs = {"uncond50": {"length": "50"}}
    ip = here / "oracle" / "input_uncond50.json"
    ip.write_text(__import__("json").dumps(inputs))
    torch.manual_seed(0)
    cfgdir = os.path.join(os.path.dirname(rfd3.__file__), "configs")
    with initialize_config_dir(version_base="1.3", config_dir=cfgdir):
        cfg = compose(config_name="inference", overrides=[
            f"ckpt_path={ckpt}", "diffusion_batch_size=1",
            f"inference_sampler.num_timesteps={args.timesteps}",
            f"inference_sampler.n_recycle={args.recycle}",
            "seed=0", "skip_existing=False", "verbose=False",
            "dump_trajectories=False", "prevalidate_inputs=False",
        ])
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    run_keys = {"inputs", "n_batches", "out_dir", "_target_"}
    init_cfg = {k: v for k, v in cfg_dict.items() if k not in run_keys}
    eng = BenchEngine(**RFD3InferenceConfig(**init_cfg))
    eng.run(inputs=str(ip), out_dir=str(here / "oracle" / "bench_out"), n_batches=1)

    t = np.array(TIMES)
    print(f"\n=== PyTorch [{DEV}]  {args.timesteps} steps x {args.recycle} recycle, 50-res ===")
    print(f"reps={len(t)}  per-design: mean {t.mean():.2f}s  min {t.min():.2f}s  "
          f"({t.mean()/args.timesteps*1000:.1f} ms/step)")


if __name__ == "__main__":
    main()
