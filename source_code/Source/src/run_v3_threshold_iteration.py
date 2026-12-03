from __future__ import annotations

import argparse

from .ga_ml.v3_threshold_policy import run_threshold_replay


def main():
    parser=argparse.ArgumentParser(description="Replay V3 threshold policies from persisted probabilities without model fits")
    parser.add_argument("--input",required=True)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    result=run_threshold_replay(args.input,args.output)
    print(f"threshold replay rows={len(result)} execution_model_fits={int(result.execution_model_fits.sum())}")


if __name__=="__main__":
    main()
