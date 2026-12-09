# In-context learning of physical dynamics

CS 182 project. A small transformer is trained from scratch on prompts that each come from a damped harmonic oscillator with randomly drawn frequency and damping. It has to infer the system from trajectory snippets in its context and forecast a new trajectory. Its forecasts are compared with a Bayes-optimal baseline, a best-fit baseline, per-system LoRA, and a PINN.

## Files

| File | What it does |
| --- | --- |
| `data.py` | Samples oscillators, builds noisy context snippets and query trajectories, and turns them into token sequences |
| `models.py` | Transformer, LoRA adapters, Bayes and least-squares baselines, PINN, and the training script |
| `analysis.py` | Evaluates every method over context size k and horizon, extracts the model's implied one-step map, fits layer-wise probes, and writes plots and `results.json` |
| `sweep.py` | Tunes LoRA and the PINN on held-out validation systems; `analysis.py --sweep` uses the result |
| `colab_v2.ipynb` | Runs the v2 experiments on a Colab GPU and saves results to Google Drive |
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

All numbers are deterministic on CPU; on a GPU, LoRA and PINN can vary slightly between runs.

## V2 experiments

`colab_v2.ipynb` runs all of these on a Colab GPU and saves the results to Google Drive.

```
python analysis.py --skip lora pinn --out results/v2_reanalysis      # v1 checkpoints, fixed implied map
python sweep.py --out results/sweep.json                             # tune LoRA and the PINN on validation systems
python analysis.py --sweep results/sweep.json --out results/v2_tuned
python models.py --seed 0 --out ckpts/uniform                         # v1 setting, per-k validation curves
python models.py --seed 0 --k_dist linear --out ckpts/klinear         # P(k) ~ k + 1
python models.py --seed 0 --ms_steps 10 --out ckpts/ms10              # adds a 10-step rollout loss
ICL_NOISE=0.05 python models.py --seed 0 --out ckpts/noise005         # set ICL_NOISE for analysis.py too
```

Analyse the training variants with `python analysis.py --ckpts "<dir>/icl_seed*.pt" --skip lora pinn --out results/v2_<name>`.

Changes from v1:
- The implied map is read at the query start, which is a noisy observation, so even the Bayes predictor's slope there is `E[M] / (1 + noise^2)`. `analysis.py` now undoes that factor before reading off (omega, gamma), computing the map error and rolling the map out. The v1 versions are kept as `map_raw` / `icl_raw`, and the Bayes map is read off the same way (`bayes_map`, `bayes_map_raw`).
- New outputs: `damping_swap.png` (forecasts from the map's (omega, gamma) with one replaced by the truth), `trajectories.png`, per-k validation curves, and paired differences between methods in `results.json`.
- LoRA and the PINN are now seeded; in v1 their initialisation changed between runs.
- Defaults reproduce v1 training exactly, and v1's transformer, Bayes, best-fit, plug-in, map and probe numbers.

## Final ablations

Section 4 of `colab_v2.ipynb`. The baseline is `v2_uniform` (d=128, 4 layers, 20k steps).

```
python models.py --seed 0 --d 64 --layers 2 --out ckpts/d64_l2
python models.py --seed 0 --d 256 --layers 8 --heads 8 --out ckpts/d256_l8
python models.py --seed 0 --steps 40000 --out ckpts/steps40k
python models.py --seed 0 --ms_steps 3 --ms_weight 0.1 --out ckpts/ms3_w01
```

Seeds 0-2 each, analysed as above into `results/v3_<name>`. `report/make_tables.py` writes `table_ablations.tex` from whichever of these exist.

The probe now runs the model in chunks of 256 prompts and keeps only the query-start token, so the d=256 model fits in memory; results are unchanged.
