from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else repo_root() / "configs" / "default.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(cfg_path.resolve())
    cfg["_repo_root"] = str(repo_root())
    return cfg


def resolve_path(cfg: dict[str, Any], relative: str | Path) -> Path:
    p = Path(relative)
    if p.is_absolute():
        return p
    return Path(cfg["_repo_root"]) / p
