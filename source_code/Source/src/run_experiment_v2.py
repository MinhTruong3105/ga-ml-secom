from __future__ import annotations
import argparse
from .ga_ml.config import load_config
from .ga_ml.v2_experiment import run_experiment_v2

def main():
    p=argparse.ArgumentParser(description="Run GA-ML Pipeline V2")
    p.add_argument("--config",default="configs/experiment_protocol_v2.yaml")
    a=p.parse_args(); result=run_experiment_v2(load_config(a.config)); print(f"V2 outputs: {result.output_directory}")
if __name__=="__main__": main()
