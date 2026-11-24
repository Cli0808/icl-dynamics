# In-context learning of physical dynamics

CS 182 project. A small transformer is trained from scratch on prompts that each come from a damped harmonic oscillator with randomly drawn frequency and damping. It has to infer the system from trajectory snippets in its context and forecast a new trajectory. Its forecasts are compared with a Bayes-optimal baseline, a best-fit baseline, per-system LoRA, and a PINN.

This is the MVP: one system, used to check that the idea works before the full project.

## Files

| File | What it does |
| --- | --- |
| `data.py` | Samples oscillators, builds noisy context snippets and query trajectories, and turns them into token sequences |
| `models.py` | Transformer, LoRA adapters, Bayes and least-squares baselines, PINN, and the training script |
| `analysis.py` | Evaluates every method over context size k and horizon, and writes plots and `results.json` |
| `proposal/` | Project proposal (LaTeX source and PDF) |
| `results/mvp/` | Plots and numbers from the first full run (3 seeds) |

## Running

```
pip install -r requirements.txt
python models.py --seed 0        # repeat with --seed 1, 2
python analysis.py               # writes figs/
```

Training uses a GPU if one is available. One run is 20k steps at batch size 64.
