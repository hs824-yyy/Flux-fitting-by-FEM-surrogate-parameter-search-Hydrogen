from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from her_approach.denoise import add_slope_target, build_denoised_curve, uniform_target
from her_approach.surrogate import SurrogateModel


def _bounds_from_cfg(cfg: dict, surrogate: SurrogateModel) -> dict[str, tuple[float, float]]:
    raw = dict(cfg["fit"].get("optim_bounds") or {})
    bounds = {}
    for name, value in raw.items():
        if value is None and name in surrogate.feature_cols:
            bounds[name] = surrogate.feature_bound(name)
        elif value is None:
            continue
        else:
            bounds[name] = (float(value[0]), float(value[1]))
    return bounds


def vector_to_params(x, bound_names, default_params, fixed_params):
    values = dict(zip(bound_names, x))
    model_params = {**default_params, **(fixed_params or {})}
    for col, val in values.items():
        if col != "y_shift":
            model_params[col] = val
    return model_params, float(values.get("y_shift", 0.0))


def build_targets(exp_df: pd.DataFrame, cfg: dict, surrogate: SurrogateModel):
    fcfg = cfg["fit"]
    plot_min, plot_max = map(float, fcfg["plot_dis_z"])
    rmse_min, rmse_max = map(float, fcfg["rmse_dis_z"])
    shape_min, shape_max = map(float, fcfg["shape_dis_z"])
    smin = float(surrogate.dataset["dis_z"].min())
    smax = float(surrogate.dataset["dis_z"].max())

    fit_min = max(rmse_min, smin)
    fit_max = min(rmse_max, smax)
    shape_fit_min = max(shape_min, smin)
    shape_fit_max = min(shape_max, smax)

    denoised_on_raw, smoothed, _ = build_denoised_curve(exp_df, cfg, plot_min, plot_max)
    rmse_target = uniform_target(smoothed, float(fcfg["denoised_rmse_step"]), fit_min, fit_max)
    shape_target = uniform_target(smoothed, float(fcfg["denoised_rmse_step"]), shape_fit_min, shape_fit_max)
    shape_target = add_slope_target(shape_target, cfg)
    return {
        "plot_min": plot_min,
        "plot_max": plot_max,
        "fit_min": fit_min,
        "fit_max": fit_max,
        "shape_min": shape_fit_min,
        "shape_max": shape_fit_max,
        "surrogate_dis_z": (smin, smax),
        "denoised_on_raw": denoised_on_raw,
        "smoothed": smoothed,
        "rmse_target": rmse_target,
        "shape_target": shape_target,
    }


def loss_terms(surrogate: SurrogateModel, exp_df: pd.DataFrame, targets: dict, cfg: dict, params: dict, y_shift: float):
    fcfg = cfg["fit"]
    z0 = float(fcfg["z_undeformed"])
    z_shift = float(fcfg["z_shift"])
    smin, smax = targets["surrogate_dis_z"]

    rmse_exp = exp_df[(exp_df["dis_z"] >= targets["fit_min"]) & (exp_df["dis_z"] <= targets["fit_max"])]
    x_rmse = rmse_exp["dis_z"].to_numpy(dtype=float)
    y_rmse = rmse_exp["i_T"].to_numpy(dtype=float)
    x_shape = targets["shape_target"]["dis_z"].to_numpy(dtype=float)
    slope_target = targets["shape_target"]["slope_target"].to_numpy(dtype=float)

    dis_z_rmse_model = x_rmse - z0 + z_shift
    dis_z_shape_model = x_shape - z0 + z_shift
    if (
        np.any((dis_z_rmse_model < smin) | (dis_z_rmse_model > smax))
        or np.any((dis_z_shape_model < smin) | (dis_z_shape_model > smax))
        or x_rmse.size == 0
        or x_shape.size == 0
    ):
        inf = float("inf")
        return {"raw_rmse": inf, "slope_rmse": inf, "weighted_slope_loss": inf, "objective": inf}

    y_sim_rmse = surrogate.predict_curve(dis_z_rmse_model, params) + y_shift
    raw_rmse = float(np.sqrt(np.mean((y_sim_rmse - y_rmse) ** 2)))
    y_sim_shape = surrogate.predict_curve(dis_z_shape_model, params) + y_shift
    dy_sim = np.gradient(y_sim_shape, x_shape)
    slope_rmse = float(np.sqrt(np.mean((dy_sim - slope_target) ** 2)))
    w = float(fcfg["slope_loss_weight"])
    return {
        "raw_rmse": raw_rmse,
        "slope_rmse": slope_rmse,
        "weighted_slope_loss": w * slope_rmse,
        "objective": raw_rmse + w * slope_rmse,
        "rmse_n_points": int(len(rmse_exp)),
        "shape_n_points": int(len(x_shape)),
    }


def weighted_quantile(values, weights, quantiles):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    quantiles = np.asarray(quantiles, dtype=float)
    sorter = np.argsort(values)
    values = values[sorter]
    weights = weights[sorter]
    cdf = np.cumsum(weights) / np.sum(weights)
    return np.interp(quantiles, cdf, values)


def posterior_summary(trace_df: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    work = trace_df.replace([np.inf, -np.inf], np.nan).dropna(subset=["objective"])
    fmin = work["objective"].min()
    delta = work["objective"] - fmin
    iqr = work["objective"].quantile(0.75) - work["objective"].quantile(0.25)
    tau = max(1e-9, 0.25 * float(iqr))
    logw = -delta / tau
    logw = logw - logw.max()
    weights = np.exp(logw)
    weights = weights / weights.sum()
    rows = []
    for name in names:
        vals = work[name].to_numpy(dtype=float)
        mean = float(np.sum(weights * vals))
        std = float(np.sqrt(np.sum(weights * (vals - mean) ** 2)))
        ci_lo, ci_hi = weighted_quantile(vals, weights, [0.025, 0.975])
        rows.append(
            {
                "parameter": name,
                "post_mean": mean,
                "post_std": std,
                "ci95_lo": float(ci_lo),
                "ci95_hi": float(ci_hi),
            }
        )
    out = pd.DataFrame(rows)
    out.attrs["tau"] = tau
    out.attrs["neff"] = float(1.0 / np.sum(weights**2))
    return out


def fit_experiment(surrogate: SurrogateModel, exp_df: pd.DataFrame, cfg: dict, n_calls: int | None = None):
    fcfg = cfg["fit"]
    targets = build_targets(exp_df, cfg, surrogate)
    bounds = _bounds_from_cfg(cfg, surrogate)
    bound_names = list(bounds.keys())
    bounds_list = list(bounds.values())
    fixed = dict(fcfg.get("fixed_params") or {})
    default_params = {**surrogate.default_params, **fixed}
    trace = []

    def objective_vec(x):
        params, y_shift = vector_to_params(x, bound_names, default_params, fixed)
        terms = loss_terms(surrogate, exp_df, targets, cfg, params, y_shift)
        record = {**params, "y_shift": y_shift, **terms}
        trace.append(record)
        return float(terms["objective"])

    n_calls = int(n_calls if n_calls is not None else fcfg["n_calls"])
    n_initial = min(int(fcfg["n_initial_points"]), max(n_calls - 1, 1))
    seed = int(fcfg["seed"])
    optimizer_used = "scipy.differential_evolution"

    try:
        from skopt import gp_minimize
        from skopt.space import Real

        dimensions = [Real(lo, hi, name=name) for name, (lo, hi) in bounds.items()]
        result = gp_minimize(
            objective_vec,
            dimensions=dimensions,
            n_calls=n_calls,
            n_initial_points=n_initial,
            acq_func="EI",
            random_state=seed,
        )
        best_x = np.array(result.x, dtype=float)
        best_obj = float(result.fun)
        optimizer_used = "skopt.gp_minimize"
    except Exception:
        result = differential_evolution(
            objective_vec,
            bounds=bounds_list,
            maxiter=max(n_calls // 20, 8),
            popsize=12,
            polish=True,
            seed=seed,
            updating="immediate",
        )
        best_x = result.x
        best_obj = float(result.fun)

    best_params, best_y_shift = vector_to_params(best_x, bound_names, default_params, fixed)
    best_terms = loss_terms(surrogate, exp_df, targets, cfg, best_params, best_y_shift)
    trace_df = pd.DataFrame(trace)
    summary_names = [n for n in bound_names if n in trace_df.columns]
    summary = posterior_summary(trace_df, summary_names) if len(trace_df) else pd.DataFrame()

    return {
        "optimizer": optimizer_used,
        "best_objective": best_obj,
        "best_params": {**best_params, "y_shift": best_y_shift},
        "best_terms": best_terms,
        "bounds": bounds,
        "targets": targets,
        "trace": trace_df,
        "uncertainty": summary,
    }
