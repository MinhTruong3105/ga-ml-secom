from __future__ import annotations

import argparse

from .ga_ml.v3_threshold_backfill import backfill_threshold_measurement


def main():
    parser=argparse.ArgumentParser(description="One-time V3 threshold measurement backfill with explicit fit accounting"); parser.add_argument("--development-output",required=True); parser.add_argument("--recovery-output",required=True); parser.add_argument("--output",required=True); args=parser.parse_args(); _,_,accounting=backfill_threshold_measurement(args.development_output,args.recovery_output,args.output); print(f"backfill_contexts={len(accounting)} execution_model_fits={int(accounting.inner_execution_model_fits.sum()+accounting.outer_execution_model_fits.sum())}")


if __name__=="__main__": main()
