from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def ensure_output_dir(path: str | Path) -> Path:
    output = Path(path)
    output.mkdir(parents=True, exist_ok=True)
    return output


def write_csv(df: pd.DataFrame, path: str | Path) -> None:
    target = Path(path)
    content = df.to_csv(index=False).encode("utf-8-sig")
    if target.exists() and target.read_bytes() == content:
        return
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_bytes(content)
    temp.replace(target)


def write_json(data: dict[str, Any], path: str | Path) -> None:
    target = Path(path)
    content = json.dumps(data, ensure_ascii=False, indent=2, default=str).encode("utf-8")
    if target.exists() and target.read_bytes() == content:
        return
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_bytes(content)
    temp.replace(target)
