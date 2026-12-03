from __future__ import annotations

import argparse
import json

from .ga_ml.v3_final_confirmation import load_final_config, run_final_confirmation


def main():
    parser=argparse.ArgumentParser(description="Run frozen V3 final nested-CV confirmation")
    parser.add_argument("--config",default="configs/stage4_final_confirmation_v3.json")
    args=parser.parse_args(); print(json.dumps(run_final_confirmation(load_final_config(args.config)),indent=2))


if __name__=="__main__": main()
