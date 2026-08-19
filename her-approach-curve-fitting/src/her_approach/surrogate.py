from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from her_approach.features import FeaturePipeline, load_comsol_dataset
from her_approach.model import TipCurrentNet


class SurrogateModel:
    def __init__(self, model: TipCurrentNet, pipeline: FeaturePipeline, cfg: dict, dataset: pd.DataFrame):
        self.model = model
        self.pipeline = pipeline
        self.cfg = cfg
        self.dataset = dataset
        self.feature_cols = pipeline.feature_cols
        self.model.eval()

    @property
    def default_params(self) -> dict[str, float]:
        return {
            col: float(self.dataset[col].median())
            for col in self.feature_cols
            if col != "dis_z"
        }

    def feature_bound(self, col: str) -> tuple[float, float]:
        return float(self.dataset[col].min()), float(self.dataset[col].max())

    def predict_i_T(self, input_df: pd.DataFrame) -> np.ndarray:
        x_scaled = self.pipeline.transform_X(input_df[self.feature_cols])
        with torch.no_grad():
            y_scaled = self.model(torch.tensor(x_scaled, dtype=torch.float32)).numpy()
        return self.pipeline.inverse_Y(y_scaled).ravel()

    def predict_curve(self, dis_z_values, params: dict) -> np.ndarray:
        inputs = pd.DataFrame({"dis_z": np.asarray(dis_z_values, dtype=float)})
        for col in self.feature_cols:
            if col == "dis_z":
                continue
            inputs[col] = params[col]
        return self.predict_i_T(inputs)


def load_surrogate(cfg: dict, comsol_csv: Path, model_path: Path, bundle_path: Path | None = None) -> SurrogateModel:
    df = load_comsol_dataset(comsol_csv, cfg)
    pipe = FeaturePipeline(cfg)
    pipe.fit(df[pipe.feature_cols], df[pipe.target_cols])

    hidden = int(cfg["train"].get("hidden", 32))
    model = TipCurrentNet(input_dim=len(pipe.transformed_feature_cols), hidden=hidden)

    loaded_from_bundle = False
    if bundle_path and Path(bundle_path).exists():
        bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
        if isinstance(bundle, dict) and "state_dict" in bundle:
            model.load_state_dict(bundle["state_dict"])
            if "feature_pipeline" in bundle:
                pipe.load_state_dict(bundle["feature_pipeline"])
            loaded_from_bundle = True

    if not loaded_from_bundle:
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Missing surrogate weights at {model_path}. Run scripts/02_train_surrogate.py first."
            )
        try:
            state = torch.load(model_path, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(model_path, map_location="cpu")
        model.load_state_dict(state)

    model.eval()
    return SurrogateModel(model, pipe, cfg, df)
