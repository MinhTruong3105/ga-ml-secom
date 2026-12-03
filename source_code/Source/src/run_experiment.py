from __future__ import annotations

import argparse

from .ga_ml.config import load_config
from .ga_ml.evaluation.experiment import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GA pipeline optimization for UCI SECOM")
    parser.add_argument("--config", default="configs/development.json", help="Path to JSON configuration")
    args = parser.parse_args()
    config = load_config(args.config)
    artifacts = run_experiment(config)
    print(f"Results written to {artifacts.output_directory}")
    print(artifacts.comparison_summary.to_string(index=False))


if __name__ == "__main__":
    main()
