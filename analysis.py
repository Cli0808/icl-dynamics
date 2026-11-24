import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import HORIZON, make_batch, tokens
from models import adapt_lora, bayes_rollout, fit_pinn, load, ls_rollout, rollout

COLORS = dict(icl="C0", lora="C1", pinn="C2", ls="0.5", bayes="k")


def sq_err(pred, true):
    return ((pred - true) ** 2).mean(-1).numpy()


def summary(a):
    """a: (seeds, n, ...) -> mean, 95% half-width. Across seeds if >1, else across instances."""
    a = a.mean(1) if a.shape[0] > 1 else a[0]
    return a.mean(0), 1.96 * a.std(0, ddof=1) / np.sqrt(a.shape[0])


@torch.no_grad()
def probe(model, k, n=2048, lam=1e-2, seed=0):
    dev = next(model.parameters()).device
    b = make_batch(n, k, g=torch.Generator().manual_seed(50_000 + seed * 100 + k))
    x, _, _ = tokens(b["ctx"], b["q_obs"][:, :1])
    _, h = model(x.to(dev), hidden=True)
    X = torch.cat([h[:, -1].cpu(), torch.ones(n, 1)], 1)
    y = torch.stack([b["omega"], b["gamma"]], 1)
    tr, te = slice(0, 3 * n // 4), slice(3 * n // 4, n)
    W = torch.linalg.solve(X[tr].T @ X[tr] + lam * torch.eye(X.shape[1]), X[tr].T @ y[tr])
    res = ((X[te] @ W - y[te]) ** 2).sum(0)
    tot = ((y[te] - y[te].mean(0)) ** 2).sum(0)
    return (1 - res / tot).numpy()


def run(args):
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    paths = sorted(glob.glob(args.ckpts))
    models = [load(p) for p in paths]
    ks, H = args.ks, HORIZON

    err = {m: np.zeros((len(models) if m in ("icl", "lora") else 1, len(ks), args.n, H)) for m in COLORS}
    theta = {m: np.zeros((len(ks), args.n, 2)) for m in ("ls", "bayes", "pinn")}
    probes = np.zeros((len(models), len(ks), 2))

    for j, k in enumerate(ks):
        b = make_batch(args.n, k, g=torch.Generator().manual_seed(777 + k))
        ctx, s0, true = b["ctx"], b["q_obs"][:, 0], b["q_true"][:, 1:]
        true_th = torch.stack([b["omega"], b["gamma"]], 1)

        pred, om, ga = ls_rollout(ctx, s0, H)
        err["ls"][0, j] = sq_err(pred, true)
        theta["ls"][j] = ((torch.stack([om, ga], 1) - true_th).abs() / true_th).numpy()

        pred, om, ga = bayes_rollout(ctx, s0, H)
        err["bayes"][0, j] = sq_err(pred, true)
        theta["bayes"][j] = ((torch.stack([om, ga], 1) - true_th).abs() / true_th).numpy()

        pred, om, ga = fit_pinn(ctx, s0, H, steps=args.pinn_steps, dev=dev)
        err["pinn"][0, j] = sq_err(pred, true)
        theta["pinn"][j] = ((torch.stack([om, ga], 1) - true_th).abs() / true_th).numpy()

        for i, (model, _) in enumerate(models):
            model.to(dev)
            err["icl"][i, j] = sq_err(rollout(model, ctx, s0, H), true)
            adapted = adapt_lora(model, ctx, steps=args.lora_steps, lr=args.lora_lr)
            err["lora"][i, j] = sq_err(rollout(adapted, ctx[:, :0], s0, H), true)
            probes[i, j] = probe(model, k, seed=i)
        print(f"k={k:>3}  " + "  ".join(f"{m} {err[m][:, j].mean():.4f}" for m in COLORS))

    fig, ax = plt.subplots(figsize=(5, 3.5))
    for i, (_, ck) in enumerate(models):
        h = ck["history"]
        ax.plot(h["step"], h["train"], color="C0", alpha=0.5, label="train" if i == 0 else None)
        ax.plot(h["step"], h["val"], color="C3", alpha=0.8, label="val" if i == 0 else None)
    ax.set(xlabel="step", ylabel="MSE", yscale="log", title=f"ICL transformer ({len(models)} seeds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{args.out}/training_curves.png", dpi=150)

    hs = [h for h in args.horizons if h <= H]
    fig, axes = plt.subplots(1, len(hs), figsize=(4 * len(hs), 3.5), sharey=True)
    for ax, h in zip(np.atleast_1d(axes), hs):
        for m, c in COLORS.items():
            mu, ci = summary(err[m][:, :, :, h - 1].transpose(0, 2, 1))
            ax.errorbar(range(len(ks)), mu, ci, color=c, marker="o", capsize=3, label=m)
        ax.set(xticks=range(len(ks)), xticklabels=ks, xlabel="k (context snippets)", yscale="log", title=f"step {h}")
    np.atleast_1d(axes)[0].set_ylabel("squared error")
    np.atleast_1d(axes)[-1].legend()
    fig.tight_layout()
    fig.savefig(f"{args.out}/error_vs_k.png", dpi=150)

    ratio = np.log10(err["icl"].mean((0, 2)) / err["bayes"].mean((0, 2)))
    fig, ax = plt.subplots(figsize=(6, 3.5))
    lim = np.abs(ratio).max()
    im = ax.imshow(ratio, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, extent=[0.5, H + 0.5, len(ks) - 0.5, -0.5])
    ax.set(yticks=range(len(ks)), yticklabels=ks, xlabel="horizon (steps)", ylabel="k", title="log10(ICL error / Bayes error)")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(f"{args.out}/icl_vs_bayes_heatmap.png", dpi=150)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.5))
    for m, ls in (("ls", "-"), ("bayes", ":"), ("pinn", "--")):
        for p, name in enumerate(("ω", "γ")):
            v = theta[m][:, :, p]
            a1.errorbar(range(len(ks)), np.median(v, 1), 1.96 * v.std(1) / np.sqrt(v.shape[1]),
                        ls=ls, color=f"C{p}", marker="o", capsize=3, label=f"{m} {name}")
    a1.set(xticks=range(len(ks)), xticklabels=ks, xlabel="k", ylabel="relative error (median)", yscale="log",
           title="parameter recovery")
    a1.legend()
    for p, name in enumerate(("ω", "γ")):
        mu = probes[:, :, p].mean(0)
        ci = 1.96 * probes[:, :, p].std(0, ddof=1) / np.sqrt(len(models)) if len(models) > 1 else 0
        a2.errorbar(range(len(ks)), mu, ci, color=f"C{p}", marker="o", capsize=3, label=name)
    a2.set(xticks=range(len(ks)), xticklabels=ks, xlabel="k", ylabel="probe R²", ylim=(-0.1, 1), title="linear probe on ICL hidden state")
    a2.legend()
    fig.tight_layout()
    fig.savefig(f"{args.out}/parameters.png", dpi=150)

    out = dict(ks=ks, horizons=hs, checkpoints=paths,
               error={m: {str(k): {str(h): float(err[m][:, j, :, h - 1].mean()) for h in hs} for j, k in enumerate(ks)}
                      for m in COLORS},
               probe_r2={str(k): probes[:, j].mean(0).tolist() for j, k in enumerate(ks)})
    with open(f"{args.out}/results.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", default="ckpts/icl_seed*.pt")
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--ks", type=int, nargs="+", default=[0, 1, 2, 4, 8, 16, 32])
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 10, 50])
    p.add_argument("--lora_steps", type=int, default=200)
    p.add_argument("--lora_lr", type=float, default=1e-3)
    p.add_argument("--pinn_steps", type=int, default=3000)
    p.add_argument("--out", default="figs")
    run(p.parse_args())
