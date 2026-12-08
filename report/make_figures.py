"""Draw the report figures that combine results from results/v2_tuned/results.json."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
r = json.load(open(os.path.join(here, "..", "results", "v2_tuned", "results.json")))
ks = r["ks"]
x = np.arange(len(ks))


def series(d, p):
    ci = [d[str(k)]["ci"] for k in ks]
    return np.array([d[str(k)]["mean"][p] for k in ks]), np.array([c[p] if c else 0.0 for c in ci])


# what the model knows about each parameter
fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
for ax, p, name in zip(axes, (1, 0), ("damping $\\gamma$", "frequency $\\omega$")):
    ceil = [r["bayes_ceiling_r2"][str(k)][p] for k in ks]
    ax.plot(x, ceil, color="k", lw=2, label="Bayes posterior mean (ceiling)")
    mu, ci = series(r["theta_r2"]["icl"], p)
    ax.errorbar(x, mu, ci, color="C0", marker="o", capsize=3, label="ICL implied map")
    mu, ci = series(r["theta_r2"]["icl_raw"], p)
    ax.plot(x, mu, color="C0", ls=":", marker="x", label="ICL implied map, not denoised (V1)")
    mu, _ = series(r["theta_r2"]["bayes_map_raw"], p)
    ax.plot(x, mu, color="0.5", ls=":", marker="x", label="Bayes map, not denoised")
    probe = [max(l[p] for l in r["probe_r2"][str(k)]["mean"]) for k in ks]
    ax.plot(x, probe, color="C3", marker="s", label="linear probe (best layer)")
    ax.set(xticks=x, xticklabels=ks, xlabel="k (context snippets)", title=name, ylim=(-0.75, 1.02))
    ax.axhline(0, color="0.8", lw=0.8, zorder=0)
axes[0].set_ylabel("$R^2$ on held-out prompts")
axes[1].legend(fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(here, "figures", "parameters_r2.png"), dpi=150)

# damping swap at step 50
fig, ax = plt.subplots(figsize=(6.4, 3.0))
for m, c, ls, lbl in (("bayes", "0.5", "--", "Bayes"), ("swap_none", "C4", "-", "ICL map's $(\\omega, \\gamma)$"),
                      ("swap_gamma", "C3", "-", "ICL $\\omega$, true $\\gamma$"), ("swap_omega", "C2", "-", "true $\\omega$, ICL $\\gamma$"),
                      ("oracle", "k", ":", "true $(\\omega, \\gamma)$")):
    mu = np.array([r["error"][m][str(k)]["50"][0] for k in ks])
    ci = np.array([r["error"][m][str(k)]["50"][1] for k in ks])
    ax.errorbar(x, mu, ci, color=c, ls=ls, marker="o", ms=4, capsize=3, label=lbl)
ax.set(xticks=x, xticklabels=ks, xlabel="k (context snippets)", ylabel="squared error, step 50", yscale="log")
ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
fig.tight_layout()
fig.savefig(os.path.join(here, "figures", "damping_swap.png"), dpi=150)
