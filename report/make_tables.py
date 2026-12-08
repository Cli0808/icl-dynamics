"""Write report/table_main.tex from results/v1/results.json."""
import json
import os

here = os.path.dirname(os.path.abspath(__file__))
r = json.load(open(os.path.join(here, "..", "results", "v1", "results.json")))
ks = r["ks"]
rows = [("bayes", "Bayes"), ("plugin", "Plug-in"), ("ls", "Least squares"), None,
        ("icl", "ICL"), ("map", "ICL map"), ("lora", "LoRA"), ("pinn", "PINN")]


def fmt(x):
    return f"{x:.3f}".lstrip("0") if x < 1 else f"{x:.2f}"


lines = [r"\begin{tabular}{@{}l" + "c" * len(ks) + "@{}}", r"\toprule",
         "$k$ & " + " & ".join(map(str, ks)) + r"\\", r"\midrule"]
for row in rows:
    if row is None:
        lines.append(r"\midrule")
        continue
    m, name = row
    cells = [f"{fmt(mu)} ({fmt(ci)})" for mu, ci in (r["error"][m][str(k)]["50"] for k in ks)]
    lines.append(name + " & " + " & ".join(cells) + r"\\")
lines += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(here, "table_main.tex"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
