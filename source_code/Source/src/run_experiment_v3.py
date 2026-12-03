from __future__ import annotations
import argparse
from .ga_ml.v3_experiment import load_v3_config, run_v3

def main():
    p=argparse.ArgumentParser(description="Run GA-ML Pipeline V3"); p.add_argument("--config",default="configs/experiment_protocol_v3.yaml"); a=p.parse_args(); result=run_v3(load_v3_config(a.config)); print(f"V3 outputs: {result.output_directory}"); print(f"quality_gate_pass={result.quality_gate_pass}"); print(f"baseline_label={result.baseline_label}")
if __name__=="__main__": main()
