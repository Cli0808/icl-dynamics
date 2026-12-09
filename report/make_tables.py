"""Write the report tables from results/<prefix>_*/results.json (prefix v3 by default; v2 for the v2 report)."""
import json
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
load = lambda name: json.load(open(os.path.join(here, "..", "results", name, "results.json")))
P = sys.argv[1] if len(sys.argv) > 1 else "v3"
r = load(f"{P}_tuned")
ks = r["ks"]


def fmt(x):
    return f"{x:.3f}".lstrip("0") if abs(x) < 1 else f"{x:.2f}"


def sfmt(x):
    return ("$-$" if x < 0 else "") + fmt(abs(x))


def write(name, lines):
    open(os.path.join(here, name), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines), "\n")


# main table: step-50 error of every method
rows = [("bayes", "Bayes"), ("plugin", "Plug-in"), ("ls", "Least squares"), None,
        ("icl", "ICL"), ("map", "ICL map"), ("lora", "LoRA (tuned)"), ("pinn", "PINN (tuned)")]
lines = [r"\begin{tabular}{@{}l" + "c" * len(ks) + "@{}}", r"\toprule", "$k$ & " + " & ".join(map(str, ks)) + r"\\", r"\midrule"]
for row in rows:
    if row is None:
        lines.append(r"\midrule")
        continue
    m, name = row
    cells = [f"{fmt(mu)} ({fmt(ci)})" for mu, ci in (r["error"][m][str(k)]["50"] for k in ks)]
    lines.append(name + " & " + " & ".join(cells) + r"\\")
write("table_main.tex", lines + [r"\bottomrule", r"\end{tabular}"])

# paired differences at step 50
pairs = [("icl-bayes", "ICL $-$ Bayes"), ("icl-plugin", "ICL $-$ plug-in"), ("map-plugin", "ICL map $-$ plug-in"),
         ("icl-lora", "ICL $-$ LoRA"), ("icl-pinn", "ICL $-$ PINN")]
lines = [r"\begin{tabular}{@{}l" + "c" * len(ks) + "@{}}", r"\toprule", "$k$ & " + " & ".join(map(str, ks)) + r"\\", r"\midrule"]
for key, name in pairs:
    cells = [f"{sfmt(v['mean'])} ({fmt(v['ci_systems'])})" for v in (r["paired"][key][str(k)]["50"] for k in ks)]
    lines.append(name + " & " + " & ".join(cells) + r"\\")
write("table_paired.tex", lines + [r"\bottomrule", r"\end{tabular}"])

# training variants
variants = [(f"{P}_uniform", "as V1 (retrained)"), (f"{P}_klinear", r"$P(k)\propto k{+}1$"),
            (f"{P}_ms10", "+ 10-step loss"), (f"{P}_noise005", r"$\sigma=0.05$")]
show = [8, 16, 32]
lines = [r"\begin{tabular}{@{}l" + "c" * (2 * len(show)) + "@{}}", r"\toprule",
         r" & \multicolumn{%d}{c}{ICL / Bayes error, step 50} & \multicolumn{%d}{c}{$\gamma$ $R^2$ from map (Bayes)}\\" % (len(show), len(show)),
         r"\cmidrule(lr){2-%d}\cmidrule(l){%d-%d}" % (len(show) + 1, len(show) + 2, 2 * len(show) + 1),
         "$k$ & " + " & ".join(map(str, show * 2)) + r"\\", r"\midrule"]
for name, label in variants:
    v = load(name)
    ratio = [v["error"]["icl"][str(k)]["50"][0] / v["error"]["bayes"][str(k)]["50"][0] for k in show]
    g = [f"{v['theta_r2']['icl'][str(k)]['mean'][1]:.2f} ({v['theta_r2']['bayes'][str(k)]['mean'][1]:.2f})".replace("-", "$-$")
         for k in show]
    lines.append(label + " & " + " & ".join(f"{x:.2f}" for x in ratio) + " & " + " & ".join(g) + r"\\")
write("table_variants.tex", lines + [r"\bottomrule", r"\end{tabular}"])

# final ablations (rows whose results exist)
ablations = [(f"{P}_uniform", "$d$=128, 4 layers (base)"), ("v3_d64_l2", "$d$=64, 2 layers"),
             ("v3_d256_l8", "$d$=256, 8 layers"), ("v3_steps40k", "40k steps"), ("v3_ms3_w01", "+ 3-step loss ($w$=0.1)"),
             ("v3_d256_l8_40k", "$d$=256, 8 layers, 40k steps")]
ablations = [a for a in ablations if os.path.exists(os.path.join(here, "..", "results", a[0], "results.json"))]
lines = [r"\begin{tabular}{@{}lr" + "c" * (2 * len(show)) + "@{}}", r"\toprule",
         r" & & \multicolumn{%d}{c}{ICL / Bayes error, step 50} & \multicolumn{%d}{c}{$\gamma$ $R^2$ from map (Bayes)}\\" % (len(show), len(show)),
         r"\cmidrule(lr){3-%d}\cmidrule(l){%d-%d}" % (len(show) + 2, len(show) + 3, 2 * len(show) + 2),
         "$k$ & Params & " + " & ".join(map(str, show * 2)) + r"\\", r"\midrule"]
for name, label in ablations:
    v = load(name)
    ratio = [v["error"]["icl"][str(k)]["50"][0] / v["error"]["bayes"][str(k)]["50"][0] for k in show]
    g = [f"{v['theta_r2']['icl'][str(k)]['mean'][1]:.2f} ({v['theta_r2']['bayes'][str(k)]['mean'][1]:.2f})".replace("-", "$-$")
         for k in show]
    p = f"{v['training'][0]['n_params'] / 1e6:.2f}M"
    lines.append(label + " & " + p + " & " + " & ".join(f"{x:.2f}" for x in ratio) + " & " + " & ".join(g) + r"\\")
write("table_ablations.tex", lines + [r"\bottomrule", r"\end{tabular}"])
