from __future__ import annotations

import argparse
import json

from .ga_ml.v3_global_registry import build_global_registry


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the read-only-source V3 global experiment registry")
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()
    state = build_global_registry(args.project_root)
    print(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()
