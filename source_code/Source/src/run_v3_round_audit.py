from __future__ import annotations

import argparse
import json

from .ga_ml.v3_rounds import audit_development, decide_round1, write_project_registry


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit V3 measurement state without rerunning experiments")
    parser.add_argument("--development-output", default="results/v3/development")
    parser.add_argument("--screening-output")
    args = parser.parse_args()
    audit = audit_development(args.development_output)
    screening = decide_round1(args.screening_output) if args.screening_output else None
    registry = write_project_registry()
    print(json.dumps({"decision": audit["decision"], "screening_decision": screening, "project_state": registry["project_state"]}, indent=2))


if __name__ == "__main__":
    main()

