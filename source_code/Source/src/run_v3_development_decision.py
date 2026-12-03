from __future__ import annotations

import argparse
import json

from .ga_ml.v3_development_decision import write_development_decision


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply the frozen V3 development decision rule")
    parser.add_argument(
        "--output",
        default="results/v3/iterations/iteration6-development-confirmation-20261030",
    )
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()
    print(json.dumps(write_development_decision(args.output, args.project_root), indent=2))


if __name__ == "__main__":
    main()
