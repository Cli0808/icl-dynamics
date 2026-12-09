"""Tune LoRA and the PINN on validation systems by forecast MSE over the full horizon.
LoRA error is averaged over all the given transformer checkpoints."""
import argparse
import glob
import itertools
import json
import os
import time

import torch

from analysis import LORA_LAYERS
from data import HORIZON, make_batch
from models import adapt_lora, device, fit_pinn, load, rollout

LORA = dict(r=[4, 16], lr=[3e-4, 1e-3, 3e-3], steps=[100, 300], layers=["attn", "all"], holdout=[1, 0])
PINN = dict(identify=[0.0, 0.6], lr_theta=[3e-3, 1e-2, 3e-2], w_phys=[0.1, 1.0, 10.0])


def grid(space):
    return [dict(zip(space, v)) for v in itertools.product(*space.values())]


def main(args):
    dev = device()
    models = [load(p)[0].to(dev) for p in sorted(glob.glob(args.ckpts))]
    val = {k: make_batch(args.n, k, g=torch.Generator().manual_seed(31_337 + k)) for k in args.ks}
    mse = lambda pred, b, n: ((pred - b["q_true"][:n, 1:]) ** 2).mean().item()
    out = dict(ckpts=sorted(glob.glob(args.ckpts)), n=args.n, n_pinn=args.n_pinn, ks=args.ks, lora_runs=[], pinn_runs=[])

    for cfg in grid(LORA):
        t0 = time.time()
        torch.manual_seed(0)
        e = [sum(mse(rollout(adapt_lora(m, b["ctx"], cfg["steps"], cfg["lr"], cfg["r"], LORA_LAYERS[cfg["layers"]],
                                        bool(cfg["holdout"])), b["ctx"][:, :0], b["q_obs"][:, 0], HORIZON), b, args.n)
                 for m in models) / len(models) for b in val.values()]
        out["lora_runs"].append(dict(cfg=cfg, mse=sum(e) / len(e), per_k=e))
        print("lora", cfg, f"{out['lora_runs'][-1]['mse']:.4f}  {time.time() - t0:.0f}s", flush=True)

    n = args.n_pinn
    for cfg in grid(PINN):
        t0 = time.time()
        torch.manual_seed(0)
        e = [mse(fit_pinn(b["ctx"][:n], b["q_obs"][:n, 0], HORIZON, steps=args.pinn_steps, dev=dev, **cfg)[0], b, n)
             for b in val.values()]
        out["pinn_runs"].append(dict(cfg=cfg, mse=sum(e) / len(e), per_k=e))
        print("pinn", cfg, f"{out['pinn_runs'][-1]['mse']:.4f}  {time.time() - t0:.0f}s", flush=True)

    best = lambda runs: min(runs, key=lambda r: r["mse"])["cfg"]
    out["lora"] = best(out["lora_runs"])
    out["pinn"] = dict(best(out["pinn_runs"]), steps=args.pinn_steps)
    print("best lora", out["lora"], "best pinn", out["pinn"])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", default="ckpts/icl_seed*.pt")
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--n_pinn", type=int, default=64)
    p.add_argument("--ks", type=int, nargs="+", default=[2, 8, 32])
    p.add_argument("--pinn_steps", type=int, default=3000)
    p.add_argument("--out", default="results/sweep.json")
    main(p.parse_args())
