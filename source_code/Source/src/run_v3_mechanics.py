from __future__ import annotations

import argparse
import json

from .ga_ml.v3_mechanics import load_mechanics_config, run_mechanics_screening


def main():
    parser=argparse.ArgumentParser(description="Run V3 GA-mechanics successive halving")
    parser.add_argument("--config",default="configs/stage2_mechanics_screening_v3.json")
    args=parser.parse_args(); result=run_mechanics_screening(load_mechanics_config(args.config)); print(json.dumps(result,indent=2))


if __name__=="__main__": main()
