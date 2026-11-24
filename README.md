# In-context learning of physical dynamics

CS 182 project. A small transformer is trained from scratch on prompts that each come from a damped harmonic oscillator with randomly drawn frequency and damping. It has to infer the system from trajectory snippets in its context and forecast a new trajectory. Its forecasts are compared with a Bayes-optimal baseline, a best-fit baseline, per-system LoRA, and a PINN.

## Files

| File | What it does |
| --- | --- |
| `data.py` | Samples oscillators, builds noisy context snippets and query trajectories, and turns them into token sequences |
| `models.py` | Transformer, LoRA adapters, Bayes and least-squares baselines, PINN, and the training script |
| `analysis.py` | Evaluates every method over context size k and horizon, extracts the model's implied one-step map, fits layer-wise probes, and writes plots and `results.json` |
| `ckpts/` | Trained transformers (3 seeds), used by every plot and table in the report |
| `results/v1/` | Plots and numbers in report V1 |
| `results/mvp/` | Earlier run used in the proposal |
| `report/` | Report (NeurIPS style); `figures/` holds copies of `results/v1/*.png` |
| `proposal/` | Project proposal |
| `logs/` | Training and analysis logs |

## Reproducing the report

```
pip install -r requirements.txt
python models.py --seed 0        # repeat with --seed 1, 2; ~6.5 min each on an RTX 5070
python analysis.py               # writes results/v1/
cp results/v1/*.png report/figures/
```

To regenerate everything from the released checkpoints without training, run `python analysis.py` directly (about 12 minutes on an RTX 5070; uses a GPU if one is available). It saves the raw per-system errors to `results/v1/arrays.npz`, so `python analysis.py --plot_only` redraws every figure and `results.json` in seconds. `python report/make_tables.py` regenerates the results table in the report.

The transformer, Bayes and least-squares numbers are deterministic; LoRA and PINN use nondeterministic GPU kernels and vary slightly between runs (within their error bars).
