#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from omni_safety.evaluation import (
    evaluate_prediction_records,
    load_prediction_records,
    write_evaluation_report,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate held-out action predictions")
    parser.add_argument("input_jsonl")
    parser.add_argument("--split", default="test", choices=("train", "validation", "test"))
    parser.add_argument(
        "--output",
        default="logs/evaluation/perception_report.json",
        help="must remain below logs/evaluation",
    )
    arguments = parser.parse_args()
    records = load_prediction_records(arguments.input_jsonl, PROJECT_ROOT)
    report = evaluate_prediction_records(records, split=arguments.split)
    output = (PROJECT_ROOT / arguments.output).resolve()
    write_evaluation_report(output, report, PROJECT_ROOT)
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    print(f"wrote {output.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
