from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split

from her_approach.features import FeaturePipeline, load_comsol_dataset
from her_approach.model import TipCurrentNet


def train_surrogate(cfg: dict, comsol_csv: Path, model_path: Path, bundle_path: Path, quick: bool = False):
    df = load_comsol_dataset(comsol_csv, cfg)
    if df.empty:
        raise ValueError(f"No rows remain after filtering {comsol_csv}")

    pipe = FeaturePipeline(cfg)
    X = df[pipe.feature_cols]
    Y = df[pipe.target_cols]
    pipe.fit(X, Y)

    X_scaled = pipe.transform_X(X)
    Y_scaled = pipe.transform_Y(Y)

    tcfg = cfg["train"]
    seed = int(tcfg["seed"])
    X_train, X_temp, Y_train, Y_temp = train_test_split(
        X_scaled, Y_scaled, test_size=float(tcfg["test_size"]), random_state=seed
    )
    X_val, X_test, Y_val, Y_test = train_test_split(
        X_temp, Y_temp, test_size=float(tcfg["val_fraction_of_test"]), random_state=seed + 13
    )

    model = TipCurrentNet(input_dim=X_scaled.shape[1], hidden=int(tcfg.get("hidden", 32)))
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=float(tcfg["lr"]))

    epochs = 300 if quick else int(tcfg["epochs"])
    print_interval = 20 if quick else int(tcfg["print_interval"])

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    Y_train_t = torch.tensor(Y_train, dtype=torch.float32)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    Y_val_t = torch.tensor(Y_val, dtype=torch.float32)

    best_val = float("inf")
    best_state = None
    best_epoch = -1

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        pred = model(X_train_t)
        loss = criterion(pred[:, 0], Y_train_t[:, 0])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_t)[:, 0], Y_val_t[:, 0]).item()
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if epoch % print_interval == 0 or epoch == epochs - 1:
            print(
                f"Epoch {epoch:5d}  train={loss.item():.6g}  val={val_loss:.6g}  "
                f"best={best_val:.6g} @{best_epoch}"
            )

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_pred = model(torch.tensor(X_test, dtype=torch.float32)).numpy()
    y_test_phys = pipe.inverse_Y(Y_test)
    y_pred_phys = pipe.inverse_Y(test_pred)
    rmse = float(np.sqrt(np.mean((y_pred_phys - y_test_phys) ** 2)))
    print(f"Test RMSE (physical i_T): {rmse:.6g}")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "feature_pipeline": pipe.state_dict(),
            "input_dim": X_scaled.shape[1],
            "hidden": int(tcfg.get("hidden", 32)),
            "test_rmse_i_T": rmse,
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "n_rows": len(df),
        },
        bundle_path,
    )
    print(f"Saved weights: {model_path}")
    print(f"Saved bundle:  {bundle_path}")
    return model, pipe, {"test_rmse": rmse, "n_rows": len(df), "n_test": len(X_test)}
