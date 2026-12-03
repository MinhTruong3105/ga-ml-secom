from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).resolve()
    text = config_path.read_text(encoding="utf-8")
    config = json.loads(text)
    config["_config_path"] = str(config_path)
    project_root = config_path.parent.parent
    for key in ("dataset_path", "output_directory"):
        value = Path(config[key])
        if not value.is_absolute():
            config[key] = str((project_root / value).resolve())
    return validate_config(config)


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    cfg = deepcopy(config)
    required = ["dataset_path", "target_column", "excluded_columns", "mode", "seeds", "cv", "ga", "search_space", "fitness", "model", "output_directory"]
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError(f"Missing configuration keys: {missing}")
    if cfg["mode"] not in {"smoke", "development", "full", "official"}:
        raise ValueError("mode must be smoke, development, full, or official")
    if not cfg["seeds"]:
        raise ValueError("At least one seed is required")
    ga_cfg = cfg["ga"]["full" if cfg["mode"] == "official" else cfg["mode"]]
    if ga_cfg["elite_size"] >= ga_cfg["population_size"]:
        raise ValueError("elite_size must be smaller than population_size")
    if ga_cfg["population_size"] < 2:
        raise ValueError("population_size must be at least 2")
    model = cfg["model"]
    if model.get("type") != "logistic_regression":
        raise ValueError("Version 1 supports only logistic_regression")
    penalty = model.get("penalty")
    solver = model.get("solver")
    if penalty != "l2":
        raise ValueError("Version 1 requires penalty='l2'")
    l2_solvers = {"lbfgs", "liblinear", "newton-cg", "newton-cholesky", "sag", "saga"}
    if solver not in l2_solvers:
        raise ValueError(f"Solver '{solver}' is not compatible with L2 in this project")
    if int(cfg["cv"]["inner_folds"]) < 2 or int(cfg["cv"]["outer_folds"]) < 2:
        raise ValueError("Inner and outer fold counts must be at least 2")
    return cfg


def resolved_config_for_output(config: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in config.items() if not k.startswith("_")}


