from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess


COLUMN_ALIASES = {
    "Position (um)": "dis_z",
    "position (um)": "dis_z",
    "z": "dis_z",
    "Tip Current (pA)": "i_T",
    "tip current (pA)": "i_T",
    "current": "i_T",
}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={c: COLUMN_ALIASES.get(c, c) for c in df.columns})


def load_experiment_table(path: str | Path, group_index: int = 1) -> pd.DataFrame:
    """Load an experimental approach curve.

    Supported formats:
    - CSV/Excel with columns dis_z, i_T
    - CSV/Excel with columns ``Position (um)``, ``Tip Current (pA)``
    - Excel with paired columns (x1,y1,x2,y2,...) selected by 1-based group_index
    """
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
        if {"dis_z", "i_T"}.issubset(set(_normalize_columns(df).columns)):
            df = _normalize_columns(df)
        elif df.shape[1] >= 2 and df.shape[1] % 2 == 0:
            v = int(group_index)
            n_groups = df.shape[1] // 2
            if not 1 <= v <= n_groups:
                raise ValueError(f"group_index={v} outside 1..{n_groups}")
            x = df.iloc[:, 2 * (v - 1)]
            y = df.iloc[:, 2 * (v - 1) + 1]
            df = pd.DataFrame({"dis_z": x, "i_T": y})
        else:
            df = _normalize_columns(df)
    else:
        df = _normalize_columns(pd.read_csv(path))

    missing = {"dis_z", "i_T"} - set(df.columns)
    if missing:
        raise ValueError(
            f"{path} is missing columns {missing}. "
            "Expected dis_z/i_T or Position (um)/Tip Current (pA)."
        )
    out = df[["dis_z", "i_T"]].astype(float).dropna().sort_values("dis_z").reset_index(drop=True)
    if out.empty:
        raise ValueError(f"No valid experimental points in {path}")
    return out


def lowess_smooth(df: pd.DataFrame, frac: float = 0.08) -> pd.DataFrame:
    x = df["dis_z"].to_numpy(dtype=float)
    y = df["i_T"].to_numpy(dtype=float)
    z = lowess(y, x, frac=frac, return_sorted=True)
    return pd.DataFrame({"dis_z": z[:, 0], "i_T": z[:, 1]})


def adaptive_sample(
    df: pd.DataFrame,
    n_points: int = 80,
    slope_weight: float = 0.7,
) -> pd.DataFrame:
    """Place more samples where |di_T/ddis_z| is large."""
    x = df["dis_z"].to_numpy(dtype=float)
    y = df["i_T"].to_numpy(dtype=float)
    order = np.argsort(x)
    x, y = x[order], y[order]
    if len(x) < 3:
        return df.copy()

    dy = np.abs(np.gradient(y, x))
    dy = dy / (dy.sum() + 1e-12)
    uniform = np.full_like(dy, 1.0 / len(dy))
    w = (1.0 - slope_weight) * uniform + slope_weight * dy
    cdf = np.cumsum(w)
    cdf = cdf / cdf[-1]
    u = np.linspace(0.0, 1.0, int(n_points))
    x_new = np.interp(u, cdf, x)
    y_new = np.interp(x_new, x, y)
    return pd.DataFrame({"dis_z": x_new, "i_T": y_new})


def preprocess_experiment(raw_df: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    exp_cfg = cfg["experiment"]
    smoothed = lowess_smooth(raw_df, frac=float(exp_cfg["lowess_frac"]))
    sampled = adaptive_sample(
        smoothed,
        n_points=int(exp_cfg["n_adaptive"]),
        slope_weight=float(exp_cfg["adaptive_slope_weight"]),
    )
    return {"raw": raw_df, "lowess": smoothed, "adaptive": sampled}
