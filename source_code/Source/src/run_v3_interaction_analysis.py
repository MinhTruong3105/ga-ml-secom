from __future__ import annotations

import argparse

from .ga_ml.v3_interaction_analysis import run_interaction_analysis


def main():
    parser=argparse.ArgumentParser(description="Analyze V3 class-weight and threshold interaction without model fits"); parser.add_argument("--development-output",required=True); parser.add_argument("--threshold-iteration",required=True); parser.add_argument("--output",required=True); args=parser.parse_args(); correlations,top,selected=run_interaction_analysis(args.development_output,args.threshold_iteration,args.output); print(f"correlations={len(correlations)} top_groups={len(top)} selected_contexts={len(selected)} execution_model_fits=0")


if __name__=="__main__": main()
