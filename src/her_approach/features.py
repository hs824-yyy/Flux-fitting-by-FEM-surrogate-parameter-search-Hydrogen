from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def load_comsol_dataset(path, cfg) -> pd.DataFrame:
    df = pd.read_csv(path).dropna().reset_index(drop=True)
    filt = cfg["features"].get("filter") or {}
    if "dis_z_min" in filt:
        df = df[df["dis_z"] >= float(filt["dis_z_min"])]
    if "kto_max" in filt:
        df = df[df["kto"] <= float(filt["kto_max"])]
    return df.reset_index(drop=True)


class FeaturePipeline:
    """Physical HER parameters <-> scaled neural-network features."""

    def __init__(self, cfg: dict):
        fcfg = cfg["features"]
        self.feature_cols = list(fcfg["feature_cols"])
        self.target_cols = list(fcfg["target_cols"])
        self.zero_log_cols = list(fcfg["zero_log_cols"])
        self.positive_log_cols = list(fcfg["positive_log_cols"])
        self.transformed_feature_cols = [
            "dis_z",
            "kto",
            "ktr_log10_shifted",
            "kso_log10_shifted",
            "ksr_log10_shifted",
            "f_log10",
            "Ra",
        ]
        self.log_offsets: dict[str, float] = {}
        self.scaler_X = StandardScaler()
        self.scaler_Y = MinMaxScaler(feature_range=(0, 1))

    def fit(self, X: pd.DataFrame, Y: pd.DataFrame) -> "FeaturePipeline":
        X = pd.DataFrame(X, columns=self.feature_cols)
        for col in self.zero_log_cols:
            positive = X.loc[X[col] > 0, col]
            if positive.empty:
                raise ValueError(f"Column {col} has no positive values; cannot choose log offset.")
            self.log_offsets[col] = float(positive.min())
        X_pre = self.preprocess(X)
        self.scaler_X.fit(X_pre)
        self.scaler_Y.fit(Y[self.target_cols])
        return self

    def preprocess(self, X: pd.DataFrame) -> pd.DataFrame:
        X_df = pd.DataFrame(X, columns=self.feature_cols).copy()
        X_pre = pd.DataFrame(index=X_df.index)
        X_pre["dis_z"] = X_df["dis_z"]
        X_pre["kto"] = X_df["kto"]
        for col in self.zero_log_cols:
            values = X_df[col].clip(lower=0)
            X_pre[f"{col}_log10_shifted"] = np.log10(values + self.log_offsets[col])
        X_pre["f_log10"] = np.log10(X_df["f"].clip(lower=np.finfo(float).tiny))
        X_pre["Ra"] = X_df["Ra"]
        return X_pre[self.transformed_feature_cols]

    def transform_X(self, X: pd.DataFrame) -> np.ndarray:
        return self.scaler_X.transform(self.preprocess(X))

    def transform_Y(self, Y: pd.DataFrame | np.ndarray) -> np.ndarray:
        Y_df = pd.DataFrame(Y, columns=self.target_cols)
        return self.scaler_Y.transform(Y_df)

    def inverse_Y(self, Y_scaled: np.ndarray) -> np.ndarray:
        return self.scaler_Y.inverse_transform(Y_scaled)

    def state_dict(self) -> dict:
        return {
            "feature_cols": self.feature_cols,
            "target_cols": self.target_cols,
            "zero_log_cols": self.zero_log_cols,
            "positive_log_cols": self.positive_log_cols,
            "transformed_feature_cols": self.transformed_feature_cols,
            "log_offsets": self.log_offsets,
            "scaler_X_mean": self.scaler_X.mean_,
            "scaler_X_scale": self.scaler_X.scale_,
            "scaler_Y_min": self.scaler_Y.min_,
            "scaler_Y_scale": self.scaler_Y.scale_,
            "scaler_Y_data_min": self.scaler_Y.data_min_,
            "scaler_Y_data_max": self.scaler_Y.data_max_,
        }

    def load_state_dict(self, state: dict) -> "FeaturePipeline":
        self.feature_cols = list(state["feature_cols"])
        self.target_cols = list(state["target_cols"])
        self.zero_log_cols = list(state["zero_log_cols"])
        self.log_offsets = {k: float(v) for k, v in state["log_offsets"].items()}
        self.scaler_X.mean_ = np.asarray(state["scaler_X_mean"])
        self.scaler_X.scale_ = np.asarray(state["scaler_X_scale"])
        self.scaler_X.var_ = self.scaler_X.scale_ ** 2
        self.scaler_X.n_features_in_ = len(self.scaler_X.mean_)
        self.scaler_Y.min_ = np.asarray(state["scaler_Y_min"])
        self.scaler_Y.scale_ = np.asarray(state["scaler_Y_scale"])
        self.scaler_Y.data_min_ = np.asarray(state["scaler_Y_data_min"])
        self.scaler_Y.data_max_ = np.asarray(state["scaler_Y_data_max"])
        self.scaler_Y.n_features_in_ = 1
        self.scaler_Y.n_samples_seen_ = 1
        return self
