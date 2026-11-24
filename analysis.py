import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats

from data import DT, GAMMA, HORIZON, NOISE, OMEGA, make_batch, roll, tokens
from models import adapt_lora, bayes_rollout, fit_pinn, load, ls_rollout, posterior, rollout, transition

COLORS = dict(icl="C0", lora="C1", pinn="C2", ls="0.5", bayes="k")
DRIFT_T = (0, 10, 25, 49)


def sq_err(pred, true):
    return ((pred - true) ** 2).mean(-1).numpy()


def ci95(a, axis=0):
    """Half-width of a 95% t-interval for the mean along `axis`."""
    n = a.shape[axis]
    return stats.t.ppf(0.975, n - 1) * a.std(axis, ddof=1) / np.sqrt(n)


def summary(a):
    """a: (seeds, n, ...) -> mean, 95% half-width. With several seeds the unit is the seed
    (its mean over the shared test systems), so the interval reflects training randomness;
    with one run it is the test system."""
    a = a.mean(1) if a.shape[0] > 1 else a[0]
    return a.mean(0), ci95(a)


def median_ci(v, n_boot=2000, seed=0):
    """v (groups, n) -> median and 95% bootstrap interval over the n instances."""
    rng = np.random.default_rng(seed)
    meds = np.median(v[:, rng.integers(0, v.shape[1], (n_boot, v.shape[1]))], 2)
    lo, hi = np.percentile(meds, [2.5, 97.5], 1)
    return np.median(v, 1), lo, hi


def fro(A, B):
    return torch.linalg.matrix_norm(A - B).numpy()


@torch.no_grad()
def implied_map(model, ctx, prefix, m=16, seed=0):
    """The next-state function the model applies at the last query position.
    The last state of `prefix` (n, t+1, 2) is replaced by m probe states z and the model's
    predictions are fit as f(z) = A z + b for each instance.
    Returns A (n,2,2), b (n,2) and the R^2 of the affine fit (n,)."""
    dev = next(model.parameters()).device
    n = ctx.shape[0]
    Z = torch.randn(m, 2, generator=torch.Generator().manual_seed(seed))
    x, _, _ = tokens(ctx, prefix)
    x = x.repeat_interleave(m, 0)
    x[:, -1, :2] = Z.repeat(n, 1)
    f = torch.cat([model(c.to(dev))[:, -1].cpu() for c in x.split(2048)]).view(n, m, 2)
    D = torch.cat([Z, torch.ones(m, 1)], 1)
    W = torch.linalg.pinv(D) @ f
    res = f - D @ W
    r2 = 1 - (res**2).sum((1, 2)) / ((f - f.mean(1, keepdim=True)) ** 2).sum((1, 2))
    return W[:, :2].transpose(1, 2), W[:, 2], r2.numpy()


def implied_theta(A, dt=DT):
    """Read (omega, gamma) off a one-step map: for M = exp(dt [[0, 1], [-w^2, -2g]]),
    det M = exp(-2 g dt) and the eigenvalue angle is dt sqrt(w^2 - g^2). Clamped to the prior box."""
    ga = -torch.log(torch.linalg.det(A).clamp_min(1e-6)) / (2 * dt)
    wd = torch.linalg.eigvals(A).angle().abs().max(1).values / dt
    om = torch.sqrt(wd**2 + ga**2)
    return torch.stack([om.clamp(*OMEGA), ga.clamp(*GAMMA)], 1)


def r2_cols(pred, y):
    return (1 - ((pred - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)).numpy()


def affine_roll(A, b, s0, H):
    out, s = [], s0
    for _ in range(H):
        s = torch.einsum("nij,nj->ni", A, s) + b
        out.append(s)
    return torch.stack(out, 1)


@torch.no_grad()
def probe(model, k, n=2048, lam=1e-2, seed=0):
    """Ridge probes for (omega, gamma) on the residual stream at the query-start token,
    one per layer (0 = embedding). Also returns the R^2 of the Bayes posterior mean on the
    same test split, which bounds what any function of the prompt can reach."""
    dev = next(model.parameters()).device
    b = make_batch(n, k, g=torch.Generator().manual_seed(50_000 + seed * 100 + k))
    x, _, _ = tokens(b["ctx"], b["q_obs"][:, :1])
    _, hs = model(x.to(dev), hidden="all")
    y = torch.stack([b["omega"], b["gamma"]], 1)
    tr, te = slice(0, 3 * n // 4), slice(3 * n // 4, n)

    def r2(pred):
        return (1 - ((pred - y[te]) ** 2).sum(0) / ((y[te] - y[te].mean(0)) ** 2).sum(0)).numpy()

    out = []
    for h in hs:
        X = h[:, -1].cpu()
        X = torch.cat([(X - X[tr].mean(0)) / (X[tr].std(0) + 1e-6), torch.ones(n, 1)], 1)
        W = torch.linalg.solve(X[tr].T @ X[tr] + lam * torch.eye(X.shape[1]), X[tr].T @ y[tr])
        out.append(r2(X[te] @ W))
    w, om, ga, _ = posterior(b["ctx"])
    return np.array(out), r2(torch.stack([w @ om, w @ ga], 1)[te])


def run(args):
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    paths = sorted(glob.glob(args.ckpts))
    models = [load(p) for p in paths]
    S, ks, H = len(models), args.ks, HORIZON

    err = {m: np.zeros((S if m in ("icl", "lora") else 1, len(ks), args.n, H)) for m in COLORS}
    err["plugin"] = np.zeros((1, len(ks), args.n, H))  # roll out the posterior-mean one-step map
    err["map"] = np.zeros((S, len(ks), args.n, H))     # roll out the ICL model's implied map
    theta = {m: np.zeros((len(ks), args.n, 2)) for m in ("ls", "bayes", "pinn")}
    theta["icl"] = np.zeros((S, len(ks), args.n, 2))  # read off the implied map A_0
    theta_r2 = {m: np.zeros((S if m == "icl" else 1, len(ks), 2)) for m in theta}
    map_err = {m: np.zeros((S if m == "icl" else 1, len(ks), args.n)) for m in ("icl", "bayes", "ls")}
    drift = np.zeros((S, len(ks), len(DRIFT_T), args.n))  # ||A_t - M||_F along the model's own rollout
    lin_r2 = np.zeros((S, len(ks), len(DRIFT_T), args.n))
    probes, ceiling = None, np.zeros((len(ks), 2))

    for j, k in enumerate(ks):
        b = make_batch(args.n, k, g=torch.Generator().manual_seed(777 + k))
        ctx, s0, true, M = b["ctx"], b["q_obs"][:, 0], b["q_true"][:, 1:], b["M"]
        true_th = torch.stack([b["omega"], b["gamma"]], 1)

        pred, om, ga = ls_rollout(ctx, s0, H)
        err["ls"][0, j] = sq_err(pred, true)
        theta["ls"][j] = ((torch.stack([om, ga], 1) - true_th).abs() / true_th).numpy()
        theta_r2["ls"][0, j] = r2_cols(torch.stack([om, ga], 1), true_th)
        map_err["ls"][0, j] = fro(transition(om, ga), M)

        pred, om, ga = bayes_rollout(ctx, s0, H)
        err["bayes"][0, j] = sq_err(pred, true)
        theta["bayes"][j] = ((torch.stack([om, ga], 1) - true_th).abs() / true_th).numpy()
        theta_r2["bayes"][0, j] = r2_cols(torch.stack([om, ga], 1), true_th)
        w, _, _, Mg = posterior(ctx)
        Mbar = torch.einsum("ng,gij->nij", w, Mg)
        err["plugin"][0, j] = sq_err(roll(Mbar, s0 / (1 + NOISE**2), H)[:, 1:], true)
        map_err["bayes"][0, j] = fro(Mbar, M)

        pred, om, ga = fit_pinn(ctx, s0, H, steps=args.pinn_steps, dev=dev)
        err["pinn"][0, j] = sq_err(pred, true)
        theta["pinn"][j] = ((torch.stack([om, ga], 1) - true_th).abs() / true_th).numpy()
        theta_r2["pinn"][0, j] = r2_cols(torch.stack([om, ga], 1), true_th)

        for i, (model, _) in enumerate(models):
            model.to(dev)
            pred = rollout(model, ctx, s0, H)
            err["icl"][i, j] = sq_err(pred, true)
            for q, t in enumerate(DRIFT_T):
                A, c, r2 = implied_map(model, ctx, torch.cat([s0[:, None], pred[:, :t]], 1))
                drift[i, j, q], lin_r2[i, j, q] = fro(A, M), r2
                if t == 0:
                    err["map"][i, j] = sq_err(affine_roll(A, c, s0, H), true)
                    map_err["icl"][i, j] = fro(A, M)
                    th = implied_theta(A)
                    theta["icl"][i, j] = ((th - true_th).abs() / true_th).numpy()
                    theta_r2["icl"][i, j] = r2_cols(th, true_th)
            adapted = adapt_lora(model, ctx, steps=args.lora_steps, lr=args.lora_lr)
            err["lora"][i, j] = sq_err(rollout(adapted, ctx[:, :0], s0, H), true)
            p, ceiling[j] = probe(model, k, seed=i)
            if probes is None:
                probes = np.zeros((S, len(ks)) + p.shape)
            probes[i, j] = p
        print(f"k={k:>3}  " + "  ".join(f"{m} {err[m][:, j, :, -1].mean():.4f}" for m in err), flush=True)

    arrays = {"theta_r2_" + m: v for m, v in theta_r2.items()}
    arrays.update({"err_" + m: v for m, v in err.items()})
    arrays.update({"theta_" + m: v for m, v in theta.items()})
    arrays.update({"maperr_" + m: v for m, v in map_err.items()})
    arrays.update(drift=drift, lin_r2=lin_r2, probes=probes, ceiling=ceiling)
    np.savez_compressed(f"{args.out}/arrays.npz", **arrays)
    runs = [dict(path=p, history=ck["history"], meta=ck.get("meta", {})) for p, (_, ck) in zip(paths, models)]
    with open(f"{args.out}/runs.json", "w") as f:
        json.dump(dict(ks=ks, n=args.n, runs=runs), f)
    plot(args)


def plot(args):
    """Figures and results.json from the arrays saved by run()."""
    A = np.load(f"{args.out}/arrays.npz")
    R = json.load(open(f"{args.out}/runs.json"))
    ks, runs, H = R["ks"], R["runs"], HORIZON
    S, paths = len(runs), [r["path"] for r in runs]
    group = lambda pre: {key[len(pre):]: A[key] for key in A.files if key.startswith(pre)}
    err, theta, map_err, theta_r2 = group("err_"), group("theta_"), group("maperr_"), group("theta_r2_")
    theta = {m: v for m, v in theta.items() if not m.startswith("r2_")}
    drift, lin_r2, probes, ceiling = A["drift"], A["lin_r2"], A["probes"], A["ceiling"]

    # ---- training curves ----
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for i, ck in enumerate(runs):
        h = ck["history"]
        ax.plot(h["step"], h["train"], color="C0", alpha=0.5, label="train" if i == 0 else None)
        ax.plot(h["step"], h["val"], color="C3", alpha=0.8, label="validation" if i == 0 else None)
    ax.axhline(NOISE**2, color="k", ls=":", lw=1, label=r"noise floor $\sigma^2$")
    ax.set(xlabel="training step", ylabel="one-step MSE (teacher forcing)", yscale="log",
           title=f"ICL transformer ({S} seeds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{args.out}/training_curves.png", dpi=150)

    # ---- error vs k ----
    hs = [h for h in args.horizons if h <= H]
    fig, axes = plt.subplots(1, len(hs), figsize=(4 * len(hs), 3.5), sharey=True)
    for ax, h in zip(np.atleast_1d(axes), hs):
        for m, c in COLORS.items():
            mu, ci = summary(err[m][:, :, :, h - 1].transpose(0, 2, 1))
            ax.errorbar(range(len(ks)), mu, ci, color=c, marker="o", capsize=3, label=m)
        ax.set(xticks=range(len(ks)), xticklabels=ks, xlabel="k (context snippets)", yscale="log",
               title=f"forecast step {h}")
    np.atleast_1d(axes)[0].set_ylabel("squared error")
    np.atleast_1d(axes)[-1].legend()
    fig.tight_layout()
    fig.savefig(f"{args.out}/error_vs_k.png", dpi=150)

    # ---- ICL / Bayes heatmap ----
    ratio = np.log10(err["icl"].mean((0, 2)) / err["bayes"].mean((0, 2)))
    fig, ax = plt.subplots(figsize=(6, 3.5))
    lim = np.abs(ratio).max()
    im = ax.imshow(ratio, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim,
                   extent=[0.5, H + 0.5, len(ks) - 0.5, -0.5])
    ax.set(yticks=range(len(ks)), yticklabels=ks, xlabel="forecast step", ylabel="k",
           title="log10(ICL error / Bayes error)")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(f"{args.out}/icl_vs_bayes_heatmap.png", dpi=150)

    # ---- Q2: where the gap to Bayes comes from ----
    show = [k for k in (1, 4, 32) if k in ks]
    steps = np.arange(1, H + 1)
    fig, axes = plt.subplots(1, len(show), figsize=(4 * len(show), 3.5), sharey=True)
    for ax, k in zip(np.atleast_1d(axes), show):
        j = ks.index(k)
        for m, c, lbl in (("bayes", "k", "Bayes (posterior predictive)"), ("plugin", "0.5", "posterior-mean map, rolled out"),
                          ("map", "C4", "ICL implied map, rolled out"), ("icl", "C0", "ICL rollout")):
            mu, ci = summary(err[m][:, j])
            ax.plot(steps, mu, color=c, label=lbl)
            ax.fill_between(steps, mu - ci, mu + ci, color=c, alpha=0.2, lw=0)
        ax.set(xlabel="forecast step", yscale="log", title=f"k = {k}")
    np.atleast_1d(axes)[0].set_ylabel("squared error")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{args.out}/decomposition.png", dpi=150)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.5))
    for m, c, lbl in (("bayes", "k", "posterior-mean map"), ("ls", "0.5", "best-fit map"), ("icl", "C0", "ICL implied map")):
        mu, ci = summary(map_err[m].transpose(0, 2, 1)[..., None])
        a1.errorbar(range(len(ks)), mu[:, 0], ci[:, 0], color=c, marker="o", capsize=3, label=lbl)
    a1.set(xticks=range(len(ks)), xticklabels=ks, xlabel="k", ylabel=r"$\|\hat M - M\|_F$", yscale="log",
           title="one-step map error")
    a1.legend()
    for q, k in enumerate(show):
        j = ks.index(k)
        mu, ci = summary(drift[:, j].transpose(0, 2, 1))
        a2.errorbar(DRIFT_T, mu, ci, color=f"C{q}", marker="o", capsize=3, label=f"k = {k}")
    a2.set(xlabel="query position t (own predictions fed back)", ylabel=r"$\|\hat M_t - M\|_F$", yscale="log",
           title="implied map along the rollout")
    a2.legend()
    fig.tight_layout()
    fig.savefig(f"{args.out}/one_step_map.png", dpi=150)

    # ---- parameters: recovery and probes ----
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.5))
    for m, ls in (("ls", "-"), ("bayes", ":"), ("pinn", "--"), ("icl", "-.")):
        th = theta[m].transpose(1, 0, 2, 3).reshape(len(ks), -1, 2) if m == "icl" else theta[m]
        for p, name in enumerate(("ω", "γ")):
            med, lo, hi = median_ci(th[:, :, p])
            a1.errorbar(range(len(ks)), med, [med - lo, hi - med], ls=ls, color=f"C{p}", marker="o", capsize=3,
                        label=f"{m} {name}")
    a1.set(xticks=range(len(ks)), xticklabels=ks, xlabel="k", ylabel="relative error (median)", yscale="log",
           title="parameter recovery")
    a1.legend(fontsize=6, ncol=2)
    for p, name in enumerate(("ω", "γ")):
        mu, ci = summary(probes[:, :, -1, p][:, None])
        a2.errorbar(range(len(ks)), mu, ci, color=f"C{p}", marker="o", capsize=3, label=f"probe {name}")
        mu, ci = summary(theta_r2["icl"][:, :, p][:, None])
        a2.errorbar(range(len(ks)), mu, ci, color=f"C{p}", marker="s", ls="-.", capsize=3, label=f"from implied map {name}")
        a2.plot(range(len(ks)), ceiling[:, p], color=f"C{p}", ls="--", label=f"Bayes ceiling {name}")
    a2.set(xticks=range(len(ks)), xticklabels=ks, xlabel="k", ylabel="R²", ylim=(-0.1, 1),
           title="decoding θ from the ICL model")
    a2.legend(fontsize=6, loc="center right")
    fig.tight_layout()
    fig.savefig(f"{args.out}/parameters.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    layers = np.arange(probes.shape[2])
    for ax, p, name in zip(axes, (0, 1), ("ω", "γ")):
        for q, k in enumerate(show):
            j = ks.index(k)
            mu, ci = summary(probes[:, j, :, p][:, None])
            ax.errorbar(layers, mu, ci, color=f"C{q}", marker="o", capsize=3, label=f"k = {k}")
            ax.axhline(ceiling[j, p], color=f"C{q}", ls="--", lw=1)
        ax.set(xticks=layers, xlabel="layer (0 = embedding)", ylim=(-0.1, 1), title=f"probe for {name} (dashed: Bayes ceiling)")
    axes[0].set_ylabel("R²")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(f"{args.out}/probe_layers.png", dpi=150)

    # ---- numbers ----
    def mci(a):
        mu, ci = summary(a[..., None])
        return [float(mu[0]), float(ci[0])]

    def table(e):
        return {str(k): {str(h): mci(e[:, j, :, h - 1]) for h in hs} for j, k in enumerate(ks)}

    out = dict(
        ks=ks, horizons=hs, n_test=R["n"], checkpoints=paths,
        note="error: [mean, 95% CI half-width]; CI over seeds (t-interval) for icl/lora/map, over test systems otherwise",
        error={m: table(err[m]) for m in err},
        map_error={m: {str(k): mci(map_err[m][:, j]) for j, k in enumerate(ks)}
                   for m in map_err},
        drift={str(k): {str(t): mci(drift[:, j, q]) for q, t in enumerate(DRIFT_T)}
               for j, k in enumerate(ks)},
        implied_map_linearity_r2={str(k): {str(t): float(np.median(lin_r2[:, j, q])) for q, t in enumerate(DRIFT_T)}
                                  for j, k in enumerate(ks)},
        probe_r2={str(k): {"mean": probes[:, j].mean(0).tolist(), "ci": ci95(probes[:, j]).tolist() if S > 1 else None}
                  for j, k in enumerate(ks)},
        bayes_ceiling_r2={str(k): ceiling[j].tolist() for j, k in enumerate(ks)},
        theta_median_rel_err={m: {str(k): np.median(theta[m][:, j].reshape(-1, 2) if m == "icl" else theta[m][j], 0).tolist()
                                  for j, k in enumerate(ks)} for m in theta},
        theta_r2={m: {str(k): {"mean": theta_r2[m][:, j].mean(0).tolist(),
                               "ci": ci95(theta_r2[m][:, j]).tolist() if theta_r2[m].shape[0] > 1 else None}
                      for j, k in enumerate(ks)} for m in theta_r2},
        training=[dict(path=ck["path"], final_train=ck["history"]["train"][-1], final_val=ck["history"]["val"][-1], **ck["meta"])
                  for ck in runs],
    )
    with open(f"{args.out}/results.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", default="ckpts/icl_seed*.pt")
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--ks", type=int, nargs="+", default=[0, 1, 2, 4, 8, 16, 32])
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 10, 50])
    p.add_argument("--lora_steps", type=int, default=200)
    p.add_argument("--lora_lr", type=float, default=1e-3)
    p.add_argument("--pinn_steps", type=int, default=3000)
    p.add_argument("--out", default="results/v1")
    p.add_argument("--plot_only", action="store_true", help="redo figures and results.json from saved arrays")
    a = p.parse_args()
    plot(a) if a.plot_only else run(a)
