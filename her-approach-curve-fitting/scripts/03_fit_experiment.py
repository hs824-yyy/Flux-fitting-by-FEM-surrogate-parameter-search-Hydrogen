#!/usr/bin/env python
"""Fit experimental HER approach curve with the trained surrogate and export parameters."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from her_approach.config import load_config, resolve_path
from her_approach.experiment import load_experiment_table
from her_approach.fit import fit_experiment
from her_approach.plots import plot_best_fit, plot_denoise, plot_param_bars, plot_trace
from her_approach.surrogate import load_surrogate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--n-calls", type=int, default=None, help="Override optimizer evaluations")
    args = parser.parse_args()

    cfg = load_config(args.config)
    exp_path = Path(args.experiment) if args.experiment else resolve_path(cfg, cfg["paths"]["experiment_csv"])
    out_dir = resolve_path(cfg, cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    exp_df = load_experiment_table(exp_path, group_index=int(cfg["experiment"]["group_index"]))
    surrogate = load_surrogate(
        cfg,
        resolve_path(cfg, cfg["paths"]["comsol_csv"]),
        resolve_path(cfg, cfg["paths"]["model_path"]),
        resolve_path(cfg, cfg["paths"]["scaler_bundle"]),
    )
    result = fit_experiment(surrogate, exp_df, cfg, n_calls=args.n_calls)

    plot_denoise(exp_df, result["targets"], cfg, out_dir / "03_denoise_target.png")
    plot_best_fit(exp_df, surrogate, result, cfg, out_dir / "03_best_fit.png")
    plot_trace(result["trace"], out_dir / "03_opt_trace.png")
    plot_param_bars(result["best_params"], result["uncertainty"], out_dir / "03_param_intervals.png")

    best = {
        "optimizer": result["optimizer"],
        "objective": result["best_objective"],
        **result["best_params"],
        **result["best_terms"],
    }
    pd.DataFrame([best]).to_csv(out_dir / "best_params.csv", index=False)
    result["trace"].to_csv(out_dir / "opt_trace.csv", index=False)
    if result["uncertainty"] is not None and not result["uncertainty"].empty:
        result["uncertainty"].to_csv(out_dir / "param_uncertainty.csv", index=False)

    result["targets"]["smoothed"].to_csv(out_dir / "denoised_smoothed_curve.csv", index=False)
    result["targets"]["rmse_target"].to_csv(out_dir / "denoised_rmse_target.csv", index=False)

    print("Optimizer:", result["optimizer"])
    print("Best objective:", result["best_objective"])
    print(json.dumps(result["best_params"], indent=2))
    print("Wrote figures and tables to", out_dir)


if __name__ == "__main__":
    main()
