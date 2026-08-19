from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save(fig, path: Path | None):
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")


def plot_preprocess(raw, lowess_df, adaptive, out_path: Path | None = None):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(raw["dis_z"], raw["i_T"], s=10, alpha=0.35, label="raw")
    ax.plot(lowess_df["dis_z"], lowess_df["i_T"], color="C1", lw=2, label="LOWESS")
    ax.plot(adaptive["dis_z"], adaptive["i_T"], "o-", color="C3", ms=3, label="adaptive samples")
    ax.set_xlabel("dis_z (um)")
    ax.set_ylabel("i_T (pA)")
    ax.set_title("HER experimental preprocessing")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    _save(fig, out_path)
    return fig


def plot_denoise(exp_df, targets, cfg, out_path: Path | None = None):
    smoothed = targets["smoothed"]
    rmse_target = targets["rmse_target"]
    shape_target = targets["shape_target"]
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 8), sharex=True)
    axes[0].scatter(exp_df["dis_z"], exp_df["i_T"], s=12, alpha=0.35, label="raw experiment")
    axes[0].plot(smoothed["dis_z"], smoothed["i_T_savgol"], color="orange", lw=1.6, alpha=0.75, label="Savitzky-Golay")
    if "i_T_bernstein" in smoothed:
        axes[0].plot(smoothed["dis_z"], smoothed["i_T_bernstein"], color="green", lw=1.8, label="monotone Bernstein")
    axes[0].plot(rmse_target["dis_z"], rmse_target["i_T"], color="black", lw=1.6, label="uniform RMSE target")
    axes[0].axvspan(targets["fit_min"], targets["fit_max"], alpha=0.08, color="blue", label="RMSE interval")
    axes[0].axvspan(targets["shape_min"], targets["shape_max"], alpha=0.08, color="purple", label="shape interval")
    axes[0].set_ylabel("i_T (pA)")
    axes[0].set_title("Denoised HER target")
    axes[0].grid(True)
    axes[0].legend(fontsize=8)

    axes[1].plot(shape_target["dis_z"], shape_target["slope_raw"], color="gray", lw=1.2, label="raw derivative")
    axes[1].plot(shape_target["dis_z"], shape_target["slope_target"], color="purple", lw=2, label="slope target")
    axes[1].set_xlabel("dis_z (um)")
    axes[1].set_ylabel("d i_T / d dis_z")
    axes[1].grid(True)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    _save(fig, out_path)
    return fig


def plot_best_fit(exp_df, surrogate, result, cfg, out_path: Path | None = None):
    fcfg = cfg["fit"]
    targets = result["targets"]
    params = dict(result["best_params"])
    y_shift = params.pop("y_shift")
    z0 = float(fcfg["z_undeformed"])
    z_shift = float(fcfg["z_shift"])
    smin, smax = targets["surrogate_dis_z"]
    plot_min = max(targets["plot_min"], smin)
    plot_max = min(targets["plot_max"], smax)
    x_plot = np.linspace(plot_min, plot_max, 500)
    y_plot = surrogate.predict_curve(x_plot - z0 + z_shift, params) + y_shift

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter(exp_df["dis_z"], exp_df["i_T"], s=12, alpha=0.35, label="raw experiment")
    ax.plot(targets["rmse_target"]["dis_z"], targets["rmse_target"]["i_T"], color="black", lw=2.2, label="denoised target")
    ax.plot(x_plot, y_plot, lw=2, label="best surrogate fit")
    ax.axvspan(targets["fit_min"], targets["fit_max"], alpha=0.08, color="blue", label="RMSE interval")
    ax.axvspan(targets["shape_min"], targets["shape_max"], alpha=0.08, color="purple", label="shape interval")
    ax.set_xlim(*fcfg["plot_dis_z"])
    if fcfg.get("y_lim"):
        ax.set_ylim(*fcfg["y_lim"])
    terms = result["best_terms"]
    ax.set_title(
        f"HER fit  objective={result['best_objective']:.4g}  "
        f"RMSE={terms['raw_rmse']:.4g}  slope RMSE={terms['slope_rmse']:.4g}"
    )
    ax.set_xlabel("dis_z (um)")
    ax.set_ylabel("i_T (pA)")
    ax.grid(True)
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, out_path)
    return fig


def plot_trace(trace_df: pd.DataFrame, out_path: Path | None = None):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.arange(1, len(trace_df) + 1), trace_df["objective"], ".-", ms=3)
    ax.set_xlabel("Evaluation")
    ax.set_ylabel("Objective")
    ax.set_title("HER surrogate optimization trace")
    ax.grid(True)
    fig.tight_layout()
    _save(fig, out_path)
    return fig


def plot_param_bars(best_params: dict, uncertainty: pd.DataFrame, out_path: Path | None = None):
    if uncertainty is None or uncertainty.empty:
        return None
    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = uncertainty["parameter"].tolist()
    means = uncertainty["post_mean"].to_numpy()
    lo = uncertainty["ci95_lo"].to_numpy()
    hi = uncertainty["ci95_hi"].to_numpy()
    y = np.arange(len(names))
    ax.barh(y, means, xerr=[means - lo, hi - means], capsize=4, alpha=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("Value")
    ax.set_title("HER fitted parameters (weighted 95% interval)")
    ax.grid(True, axis="x")
    fig.tight_layout()
    _save(fig, out_path)
    return fig
