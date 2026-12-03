from __future__ import annotations

import argparse
import json

from .ga_ml.v3_final_freeze import freeze_final_protocol


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the V3 final development scorecard and official freeze manifest")
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()
    print(json.dumps(freeze_final_protocol(args.project_root), indent=2))


if __name__ == "__main__":
    main()
