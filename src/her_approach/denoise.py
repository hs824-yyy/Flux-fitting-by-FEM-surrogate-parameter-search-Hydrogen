from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import savgol_filter
from scipy.special import comb


def make_savgol_window(requested_window: int, n_points: int, polyorder: int) -> int:
    window = min(requested_window, n_points if n_points % 2 == 1 else n_points - 1)
    window = max(window, polyorder + 2)
    if window % 2 == 0:
        window += 1
    if window > n_points:
        window = n_points if n_points % 2 == 1 else n_points - 1
    if window <= polyorder:
        raise ValueError("Not enough points for the requested Savitzky-Golay smoothing.")
    return window


def bernstein_basis(x_scaled: np.ndarray, degree: int) -> np.ndarray:
    x_scaled = np.clip(np.asarray(x_scaled, dtype=float), 0.0, 1.0)
    k = np.arange(degree + 1)
    return comb(degree, k) * (x_scaled[:, None] ** k) * ((1.0 - x_scaled[:, None]) ** (degree - k))


def fit_monotone_bernstein(x, y, sample_weight, degree, smoothness_weight, increasing):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    sample_weight = np.asarray(sample_weight, dtype=float)

    x_min = float(np.min(x))
    x_max = float(np.max(x))
    x_scaled = (x - x_min) / max(x_max - x_min, 1e-12)
    basis = bernstein_basis(x_scaled, degree)

    coeff_x = np.linspace(0.0, 1.0, degree + 1)
    coeff0 = np.interp(coeff_x, x_scaled, y)
    weight_norm = sample_weight / np.mean(sample_weight)

    def objective(coeff):
        y_fit = basis @ coeff
        data_loss = np.mean(weight_norm * (y_fit - y) ** 2)
        curvature_loss = np.mean(np.diff(coeff, n=2) ** 2) if len(coeff) > 2 else 0.0
        return data_loss + smoothness_weight * curvature_loss

    if increasing:
        constraints = ({"type": "ineq", "fun": lambda coeff: np.diff(coeff)},)
    else:
        constraints = ({"type": "ineq", "fun": lambda coeff: -np.diff(coeff)},)

    result = minimize(
        objective,
        coeff0,
        method="SLSQP",
        constraints=constraints,
        options={"maxiter": 2000, "ftol": 1e-12},
    )

    coeff = result.x

    def evaluate(x_eval):
        x_eval = np.asarray(x_eval, dtype=float)
        x_eval_scaled = np.clip((x_eval - x_min) / max(x_max - x_min, 1e-12), 0.0, 1.0)
        return bernstein_basis(x_eval_scaled, degree) @ coeff

    return evaluate, coeff, result


def build_denoised_curve(exp_df: pd.DataFrame, cfg: dict, x_min: float, x_max: float):
    dcfg = cfg["denoise"]
    raw = exp_df[(exp_df["dis_z"] >= x_min) & (exp_df["dis_z"] <= x_max)].copy()
    if raw.empty:
        raise ValueError(f"No experimental points in {x_min} <= dis_z <= {x_max}.")

    n_bins = int(dcfg["n_bins"])
    bin_edges = np.linspace(x_min, x_max, n_bins + 1)
    raw["dis_z_bin"] = pd.cut(raw["dis_z"], bins=bin_edges, include_lowest=True)
    binned = (
        raw.groupby("dis_z_bin", observed=True)
        .agg(dis_z=("dis_z", "mean"), i_T=("i_T", "mean"), n_points=("i_T", "size"))
        .dropna()
        .reset_index(drop=True)
    )

    window = make_savgol_window(int(dcfg["savgol_window"]), len(binned), int(dcfg["savgol_polyorder"]))
    smoothed = binned[["dis_z", "i_T", "n_points"]].copy()
    smoothed["i_T_savgol"] = savgol_filter(
        binned["i_T"].to_numpy(dtype=float),
        window_length=window,
        polyorder=int(dcfg["savgol_polyorder"]),
        mode="interp",
    )

    bernstein_eval = None
    if dcfg.get("use_monotone_bernstein", True):
        bernstein_eval, _, _ = fit_monotone_bernstein(
            smoothed["dis_z"].to_numpy(dtype=float),
            smoothed["i_T_savgol"].to_numpy(dtype=float),
            smoothed["n_points"].to_numpy(dtype=float),
            degree=int(dcfg["bernstein_degree"]),
            smoothness_weight=float(dcfg["bernstein_smoothness_weight"]),
            increasing=bool(dcfg["monotonic_increasing"]),
        )
        smoothed["i_T_bernstein"] = bernstein_eval(smoothed["dis_z"].to_numpy(dtype=float))
        smoothed["i_T"] = smoothed["i_T_bernstein"]
    else:
        smoothed["i_T_bernstein"] = np.nan
        smoothed["i_T"] = smoothed["i_T_savgol"]

    denoised_on_raw = raw[["dis_z"]].copy()
    if bernstein_eval is not None:
        denoised_on_raw["i_T"] = bernstein_eval(denoised_on_raw["dis_z"].to_numpy(dtype=float))
    else:
        denoised_on_raw["i_T"] = np.interp(
            denoised_on_raw["dis_z"].to_numpy(dtype=float),
            smoothed["dis_z"].to_numpy(dtype=float),
            smoothed["i_T"].to_numpy(dtype=float),
        )
    return denoised_on_raw, smoothed, window


def uniform_target(smoothed: pd.DataFrame, step: float, x_min: float, x_max: float) -> pd.DataFrame:
    if x_max <= x_min:
        raise ValueError(f"Invalid interval: {x_min} to {x_max}")
    n_points = int(np.floor((x_max - x_min) / step)) + 1
    x_uniform = x_min + np.arange(n_points) * step
    if x_uniform[-1] < x_max:
        x_uniform = np.append(x_uniform, x_max)
    y_uniform = np.interp(
        x_uniform,
        smoothed["dis_z"].to_numpy(dtype=float),
        smoothed["i_T"].to_numpy(dtype=float),
    )
    return pd.DataFrame({"dis_z": x_uniform, "i_T": y_uniform})


def add_slope_target(shape_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    dcfg = cfg["denoise"]
    out = shape_df.copy()
    slope_raw = np.gradient(out["i_T"].to_numpy(dtype=float), out["dis_z"].to_numpy(dtype=float))
    window = make_savgol_window(
        int(dcfg["shape_derivative_savgol_window"]),
        len(out),
        int(dcfg["shape_derivative_savgol_polyorder"]),
    )
    if dcfg.get("use_smoothed_derivative_target", True):
        slope_target = savgol_filter(
            slope_raw,
            window_length=window,
            polyorder=int(dcfg["shape_derivative_savgol_polyorder"]),
            mode="interp",
        )
    else:
        slope_target = slope_raw
    out["slope_raw"] = slope_raw
    out["slope_target"] = slope_target
    return out
