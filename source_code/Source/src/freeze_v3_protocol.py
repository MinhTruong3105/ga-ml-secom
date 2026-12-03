from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    patterns = ("src/**/*.py", "tests/**/*.py")
    files = sorted({path for pattern in patterns for path in root.glob(pattern) if path.is_file()})
    files.extend(root / name for name in ("requirements.txt", "configs/official_v3.yaml", "configs/development_v3.yaml"))
    records = [
        {
            "relative_path": path.relative_to(root).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in sorted(set(files))
    ]
    payload = {
        "freeze_name": "v3.0-official-protocol",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "file_count": len(records),
        "files": records,
    }
    target = root / "configs" / "OFFICIAL_V3_SOURCE_MANIFEST.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {target} with {len(records)} files")


if __name__ == "__main__":
    main()
