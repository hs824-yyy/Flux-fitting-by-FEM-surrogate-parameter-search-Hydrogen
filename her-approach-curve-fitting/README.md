# Fitting HER Approach Curves by FEM-Surrogate Parameter Search

Train a neural stand-in on 2D COMSOL SECM samples, then search a multi-parameter space to fit experimental HER approach curves. Each trial evaluates the surrogate instead of running a FEM solve.

```text
raw i_T(z)
    -> LOWESS / bin + Savitzky-Golay / monotone Bernstein
    -> COMSOL 2D HER model  (dis_z, kto, ktr, kso, ksr, f, Ra) -> i_T
    -> PyTorch surrogate
    -> Bayesian / DE search over parameters
    -> best values + uncertainty + overlay figure
```

## Pipeline

| Step | What it does | Entry point |
|------|----------------|-------------|
| 1 Experiment processing | LOWESS smoothing and slope-weighted adaptive sampling | `python scripts/01_preprocess_experiment.py` |
| 2 COMSOL sampling | Sobol samples; solve tip current at each point | MATLAB `matlab/generate_comsol_dataset.m` |
| 3 Surrogate | Train `i_T = NN(dis_z, kto, ktr, kso, ksr, f, Ra)` | `python scripts/02_train_surrogate.py` |
| 4 Fit and plot | Denoised target + RMSE/slope loss + parameter intervals | `python scripts/03_fit_experiment.py` |

Optional: skip the surrogate and run Bayesian optimization against COMSOL directly with `matlab/fit_experiment_with_comsol.m`. Overlay a single COMSOL curve with `matlab/plot_comsol_vs_experiment.m`.

## Quantities

Axisymmetric 2D HER SECM model. Tip current integral:

```text
i_T = ∫ 2 π r · nflux(cH2) · F · 2  dℓ     [pA]
```

| Symbol | Meaning | Unit | Default sampling range |
|--------|---------|------|------------------------|
| `dis_z` | tip–substrate distance | µm | 0.01–0.46 |
| `kto` | tip oxidation rate constant | cm/s | 0.1–15 |
| `ktr` | tip reduction rate constant | cm/s | 0–0.1 (includes exact 0) |
| `kso` | substrate oxidation rate constant | cm/s | 0–0.1 |
| `ksr` | substrate reduction rate constant | cm/s | 0–0.1 |
| `f` | H2 generation flux | nmol/(cm²·s) | 500–25000 (log) |
| `Ra` | aperture radius | nm | 10–60 |
| `i_T` | tip current | pA | network output |

By default `ktr/kso/ksr` are held at 0 and the search is over `Ra`, `f`, `kto`, and `y_shift`. Change this in `configs/default.yaml`.

## Install

```bash
cd her-approach-curve-fitting
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
```

The COMSOL step needs MATLAB + LiveLink. The Python fit can use the CSV tables and `models/her_it_surrogate.pth` already in this repo.

## Quick Python fit

```bash
python scripts/01_preprocess_experiment.py
python scripts/03_fit_experiment.py --n-calls 40
```

Outputs land in `outputs/`:

- `03_best_fit.png` — experiment, denoised curve, and best surrogate overlay
- `03_param_intervals.png` — weighted 95% parameter intervals
- `best_params.csv` — best-fit values
- `param_uncertainty.csv` — empirical uncertainty (not a formal Bayesian posterior)

Retrain the surrogate:

```bash
python scripts/02_train_surrogate.py
# Short smoke test
python scripts/02_train_surrogate.py --quick --csv data/comsol/dataset_HER_sample.csv
```

Training drops rows with `dis_z < 0.01` or `kto > 10`, matching `actraining_kto_le15`. Features: shift-log10 on `ktr/kso/ksr`, log10 on `f`, linear on the rest, then `StandardScaler`; `i_T` is MinMax-scaled.

## Objective

```text
J = RMSE(i_T_model, i_T_raw; z in RMSE window)
  + λ · RMSE(d i_T / dz, denoised slope; z in shape window)
```

Denoising: bin-average in `dis_z`, Savitzky-Golay, then a monotone decreasing Bernstein fit. Coordinates match MATLAB: `z_model = z_phys - z_undeformed + z_shift`.

## Layout

```text
configs/default.yaml          paths, ranges, fit windows
matlab/                       COMSOL LiveLink scripts
src/her_approach/             preprocess / network / fit / plots
scripts/                      command-line entry points
data/experimental/            experimental CSV
data/comsol/                  COMSOL sample tables
comsol_models/                MPH files
models/                       trained weights
```

## Push to GitHub

Install [Git](https://git-scm.com/) if needed, then:

```bash
cd her-approach-curve-fitting
git init -b main
git add -A
git commit -m "Initial HER approach-curve fitting pipeline"
gh repo create her-approach-curve-fitting --private --source . --remote origin --push
```

Without `gh`, create an empty repo on the GitHub website and:

```bash
git remote add origin https://github.com/<user>/her-approach-curve-fitting.git
git push -u origin main
```

The MPH files and full CSVs are about 20 MB. To keep a public repo without the models, add `comsol_models/*.mph` and `data/comsol/*.csv` to `.gitignore`. This repository is MIT-licensed; do not also use GitHub's "Add a license" box, or you will duplicate `LICENSE`.
