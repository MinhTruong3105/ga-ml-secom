from __future__ import annotations

import argparse
import json

from .ga_ml.v3_budget_confirmation import load_budget_config, run_budget_confirmation


def main():
    parser=argparse.ArgumentParser(description="Run checkpointed V3 budget confirmation")
    parser.add_argument("--config",default="configs/stage3_budget_confirmation_v3.json")
    args=parser.parse_args(); result=run_budget_confirmation(load_budget_config(args.config)); print(json.dumps(result,indent=2))


if __name__=="__main__": main()
