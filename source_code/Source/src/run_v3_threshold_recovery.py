from __future__ import annotations

import argparse

from .ga_ml.v3_threshold_recovery import recover_development_threshold_curves


def main():
    parser=argparse.ArgumentParser(description="Recover V3 fold threshold curves from exact prediction-cache hits without fitting models")
    parser.add_argument("--development-output",required=True); parser.add_argument("--output",required=True); args=parser.parse_args(); curves,manifest=recover_development_threshold_curves(args.development_output,args.output); print(f"recovered_contexts={int(manifest.status.eq('recovered_zero_fit').sum())} curve_rows={len(curves)} execution_model_fits=0")


if __name__=="__main__": main()
