#!/usr/bin/env python
"""Step 3 of the Python path: train i_T surrogate from COMSOL samples."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from her_approach.config import load_config, resolve_path
from her_approach.train import train_surrogate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--quick", action="store_true", help="Short training run for a smoke test")
    parser.add_argument("--csv", default=None, help="Override COMSOL dataset CSV")
    args = parser.parse_args()

    cfg = load_config(args.config)
    csv_path = Path(args.csv) if args.csv else resolve_path(cfg, cfg["paths"]["comsol_csv"])
    model_path = resolve_path(cfg, cfg["paths"]["model_path"])
    bundle_path = resolve_path(cfg, cfg["paths"]["scaler_bundle"])
    train_surrogate(cfg, csv_path, model_path, bundle_path, quick=args.quick)


if __name__ == "__main__":
    main()
