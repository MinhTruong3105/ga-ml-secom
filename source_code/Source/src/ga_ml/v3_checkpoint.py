from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _slug(value: Any) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value)).strip(".-")
    if not text:
        raise ValueError("Checkpoint identity component is empty")
    return text[:100]


@dataclass(frozen=True)
class CheckpointIdentity:
    experiment_id: str
    method: str
    ablation: str
    seed: int
    outer_fold: int

    def parts(self) -> tuple[str, ...]:
        return (_slug(self.experiment_id), _slug(self.method), _slug(self.ablation), str(int(self.seed)), str(int(self.outer_fold)))


class CheckpointCorruptionError(RuntimeError):
    pass


class CheckpointMismatchError(RuntimeError):
    pass


class CheckpointStore:
    """Atomic, checksummed experiment state with strict config/split identity checks."""

    VALID_STATES = {"pending", "running", "completed", "failed", "interrupted"}

    def __init__(self, root: str | Path, pipeline_version: str = "v3"):
        self.root = Path(root)
        self.pipeline_version = pipeline_version
        self.root.mkdir(parents=True, exist_ok=True)

    def state_path(self, identity: CheckpointIdentity) -> Path:
        return self.root.joinpath(*identity.parts(), "state.json")

    def save(self, identity: CheckpointIdentity, payload: dict[str, Any]) -> Path:
        status = payload.get("status")
        if status not in self.VALID_STATES:
            raise ValueError(f"Invalid checkpoint status: {status}")
        body = {**payload, "pipeline_version": self.pipeline_version, "identity": identity.__dict__}
        envelope = {"checksum": sha256_json(body), "payload": body}
        target = self.state_path(identity)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=".state-", suffix=".tmp", dir=target.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(envelope, handle, ensure_ascii=False, sort_keys=True, indent=2, default=str)
                handle.flush(); os.fsync(handle.fileno())
            os.replace(temp_name, target)
        finally:
            if os.path.exists(temp_name): os.unlink(temp_name)
        return target

    def load(self, identity: CheckpointIdentity, config_hash: str | None = None, split_hash: str | None = None) -> dict[str, Any] | None:
        target = self.state_path(identity)
        if not target.exists(): return None
        try:
            envelope = json.loads(target.read_text(encoding="utf-8"))
            payload = envelope["payload"]
        except Exception as exc:
            raise CheckpointCorruptionError(f"Unreadable checkpoint {target}: {exc}") from exc
        if envelope.get("checksum") != sha256_json(payload):
            raise CheckpointCorruptionError(f"Checksum mismatch: {target}")
        if payload.get("pipeline_version") != self.pipeline_version:
            raise CheckpointMismatchError("Pipeline version mismatch")
        if payload.get("identity") != identity.__dict__:
            raise CheckpointMismatchError("Checkpoint identity mismatch")
        if config_hash is not None and payload.get("config_hash") != config_hash:
            raise CheckpointMismatchError("Config hash mismatch")
        if split_hash is not None and payload.get("split_hash") != split_hash:
            raise CheckpointMismatchError("Split hash mismatch")
        return payload

    def manifest(self) -> pd.DataFrame:
        rows = []
        for path in sorted(self.root.rglob("state.json")):
            try:
                envelope = json.loads(path.read_text(encoding="utf-8")); payload = envelope["payload"]
                valid = envelope.get("checksum") == sha256_json(payload)
                ident = payload.get("identity", {})
                rows.append({"pipeline_version": payload.get("pipeline_version"), **ident,
                    "generation": payload.get("generation", -1), "population_index": payload.get("population_index", -1),
                    "chromosome_id": payload.get("last_chromosome_id", ""), "status": payload.get("status"),
                    "config_hash": payload.get("config_hash"), "split_hash": payload.get("split_hash"),
                    "checkpoint_path": str(path), "checksum_valid": valid, "updated_at_utc": payload.get("updated_at_utc", "")})
            except Exception as exc:
                rows.append({"checkpoint_path": str(path), "status": "failed", "checksum_valid": False, "error": str(exc)})
        return pd.DataFrame(rows)

    def write_manifest(self, target: str | Path) -> None:
        frame = self.manifest()
        target = Path(target); target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(target.suffix + ".tmp")
        frame.to_csv(temp, index=False, encoding="utf-8-sig")
        os.replace(temp, target)
