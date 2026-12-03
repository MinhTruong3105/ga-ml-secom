from __future__ import annotations

import argparse
import json

from .ga_ml.v3_stage5_analysis import load_analysis_config, run_stage5_analysis


def main():
    parser=argparse.ArgumentParser(description="Analyze frozen V3 artifacts without model fitting")
    parser.add_argument("--config",default="configs/stage5_analysis_v3.json")
    args=parser.parse_args(); print(json.dumps(run_stage5_analysis(load_analysis_config(args.config)),indent=2))


if __name__=="__main__": main()
