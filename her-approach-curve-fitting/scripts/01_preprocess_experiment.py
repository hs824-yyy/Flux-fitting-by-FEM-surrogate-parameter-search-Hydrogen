#!/usr/bin/env python
"""Step 1: experimental measurement processing (LOWESS + adaptive sampling)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from her_approach.config import load_config, resolve_path
from her_approach.experiment import load_experiment_table, preprocess_experiment
from her_approach.plots import plot_preprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--input", default=None, help="Override experimental CSV/Excel path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_path = Path(args.input) if args.input else resolve_path(cfg, cfg["paths"]["experiment_csv"])
    out_dir = resolve_path(cfg, cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_experiment_table(raw_path, group_index=int(cfg["experiment"]["group_index"]))
    parts = preprocess_experiment(raw, cfg)

    parts["raw"].to_csv(out_dir / "experiment_raw.csv", index=False)
    parts["lowess"].to_csv(out_dir / "experiment_lowess.csv", index=False)
    parts["adaptive"].to_csv(out_dir / "experiment_adaptive_samples.csv", index=False)
    plot_preprocess(parts["raw"], parts["lowess"], parts["adaptive"], out_dir / "01_preprocess.png")
    print(f"Loaded {len(parts['raw'])} raw points from {raw_path}")
    print(f"Wrote LOWESS and adaptive samples to {out_dir}")


if __name__ == "__main__":
    main()
