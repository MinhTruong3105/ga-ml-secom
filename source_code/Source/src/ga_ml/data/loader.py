from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class DatasetBundle:
    X: pd.DataFrame
    y: pd.Series
    sample_ids: pd.Series


def load_dataset(
    path: str | Path,
    target_column: str = "label",
    excluded_columns: list[str] | None = None,
) -> DatasetBundle:
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    df = pd.read_csv(data_path)
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' is absent")

    y = pd.to_numeric(df[target_column], errors="coerce")
    if y.isna().any() or not set(y.unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0/1 without missing values")
    y = y.astype(int).rename(target_column)

    excluded = set(excluded_columns or []) | {target_column, "timestamp"}
    sample_ids = df["sample_id"].copy() if "sample_id" in df.columns else pd.Series(df.index, name="sample_id")
    feature_columns = [c for c in df.columns if c not in excluded]
    if not feature_columns:
        raise ValueError("No model features remain after exclusions")
    X = df[feature_columns].copy()
    non_numeric = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if non_numeric:
        raise TypeError(f"Non-numeric model features: {non_numeric}")
    forbidden = {target_column, "sample_id", "timestamp"}.intersection(X.columns)
    if forbidden:
        raise AssertionError(f"Forbidden model columns leaked into X: {sorted(forbidden)}")
    return DatasetBundle(X=X, y=y, sample_ids=sample_ids)
