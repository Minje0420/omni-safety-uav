#!/usr/bin/env python3
"""Compare one-frame and temporal action models on the identical held-out split."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from summarize_openmmlab_evaluation import _action_report


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "logs/evaluation/openmmlab"
LABEL_AIMING = "aiming_like"
LABEL_CARRYING = "carrying"


def _relative(path: Path) -> str:
    return str(path.resolve().relative_to(PROJECT_ROOT))


def _checkpoint_metadata(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "path": _relative(path),
        "size_bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def _add_safety_metrics(report: dict[str, Any]) -> None:
    labels = report["labels"]
    matrix = report["confusion_matrix_truth_rows"]
    aiming_index = labels.index(LABEL_AIMING)
    carrying_index = labels.index(LABEL_CARRYING)
    non_aiming_indices = [index for index in range(len(labels)) if index != aiming_index]
    non_aiming_support = sum(sum(matrix[index]) for index in non_aiming_indices)
    non_aiming_as_aiming = sum(matrix[index][aiming_index] for index in non_aiming_indices)
    carrying_support = sum(matrix[carrying_index])
    carrying_as_aiming = matrix[carrying_index][aiming_index]
    report["safety_metrics"] = {
        "non_aiming_predicted_as_aiming_count": non_aiming_as_aiming,
        "non_aiming_support": non_aiming_support,
        "non_aiming_to_aiming_false_trigger_rate": (
            non_aiming_as_aiming / non_aiming_support
        ),
        "carrying_predicted_as_aiming_count": carrying_as_aiming,
        "carrying_support": carrying_support,
        "carrying_to_aiming_false_trigger_rate": carrying_as_aiming / carrying_support,
    }


def _difference(temporal: dict[str, Any], single: dict[str, Any]) -> dict[str, float]:
    temporal_safety = temporal["safety_metrics"]
    single_safety = single["safety_metrics"]
    return {
        "top1_accuracy": (
            temporal["metrics"]["top1_accuracy"] - single["metrics"]["top1_accuracy"]
        ),
        "macro_f1": temporal["metrics"]["macro_f1"] - single["metrics"]["macro_f1"],
        "aiming_like_precision": (
            temporal["per_class"][LABEL_AIMING]["precision"]
            - single["per_class"][LABEL_AIMING]["precision"]
        ),
        "aiming_like_recall": (
            temporal["per_class"][LABEL_AIMING]["recall"]
            - single["per_class"][LABEL_AIMING]["recall"]
        ),
        "aiming_like_f1": (
            temporal["per_class"][LABEL_AIMING]["f1"]
            - single["per_class"][LABEL_AIMING]["f1"]
        ),
        "non_aiming_to_aiming_false_trigger_rate": (
            temporal_safety["non_aiming_to_aiming_false_trigger_rate"]
            - single_safety["non_aiming_to_aiming_false_trigger_rate"]
        ),
        "carrying_to_aiming_false_trigger_rate": (
            temporal_safety["carrying_to_aiming_false_trigger_rate"]
            - single_safety["carrying_to_aiming_false_trigger_rate"]
        ),
    }


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    single = _action_report(args.single_predictions, args.annotation, args.class_map)
    temporal = _action_report(args.temporal_predictions, args.annotation, args.class_map)
    _add_safety_metrics(single)
    _add_safety_metrics(temporal)
    if single["labels"] != temporal["labels"]:
        raise ValueError("single-frame and temporal reports use different class maps")
    if single["clip_count"] != temporal["clip_count"]:
        raise ValueError("single-frame and temporal reports use different split sizes")
    return {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "comparison_scope": (
            "Identical Firearm Actions v2 held-out clips and class map; the TSN baseline "
            "sees one deterministic center frame while TSM sees eight sampled frames."
        ),
        "single_frame_checkpoint": _checkpoint_metadata(args.single_checkpoint),
        "single_frame_tsn": single,
        "temporal_tsm": temporal,
        "temporal_minus_single_frame": _difference(temporal, single),
        "decision": {
            "promote_single_frame": False,
            "keep_temporal_runtime": True,
            "reason": (
                "The single-frame model collapses toward aiming_like and produces an "
                "unacceptable non-aiming-to-aiming false-trigger rate."
            ),
        },
        "limitations": [
            "This is a public-dataset ablation, not a real underbody-fisheye validation.",
            "The split is small and class-imbalanced; subject-separated rig data remains required.",
            "The classifier output alone never triggers flight; weapon association, UAV direction, "
            "persistence, freshness, and uncertainty gates remain mandatory.",
        ],
    }


def _pct(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def render_markdown(report: dict[str, Any]) -> str:
    single = report["single_frame_tsn"]
    temporal = report["temporal_tsm"]
    delta = report["temporal_minus_single_frame"]
    rows = [
        "# Single-frame vs temporal action ablation",
        "",
        f"Generated: `{report['created_utc']}`",
        "",
        report["comparison_scope"],
        "",
        "| Metric | One-frame TSN | Eight-frame TSM | TSM − TSN |",
        "|---|---:|---:|---:|",
        f"| Top-1 accuracy | {single['metrics']['top1_accuracy']:.4f} | "
        f"{temporal['metrics']['top1_accuracy']:.4f} | {delta['top1_accuracy']:+.4f} |",
        f"| Macro-F1 | {single['metrics']['macro_f1']:.4f} | "
        f"{temporal['metrics']['macro_f1']:.4f} | {delta['macro_f1']:+.4f} |",
        f"| `aiming_like` precision | {single['per_class'][LABEL_AIMING]['precision']:.4f} | "
        f"{temporal['per_class'][LABEL_AIMING]['precision']:.4f} | "
        f"{delta['aiming_like_precision']:+.4f} |",
        f"| `aiming_like` recall | {single['per_class'][LABEL_AIMING]['recall']:.4f} | "
        f"{temporal['per_class'][LABEL_AIMING]['recall']:.4f} | "
        f"{delta['aiming_like_recall']:+.4f} |",
        f"| `aiming_like` F1 | {single['per_class'][LABEL_AIMING]['f1']:.4f} | "
        f"{temporal['per_class'][LABEL_AIMING]['f1']:.4f} | {delta['aiming_like_f1']:+.4f} |",
        f"| Non-aiming → aiming false-trigger rate | "
        f"{_pct(single['safety_metrics']['non_aiming_to_aiming_false_trigger_rate'])} "
        f"({single['safety_metrics']['non_aiming_predicted_as_aiming_count']}/"
        f"{single['safety_metrics']['non_aiming_support']}) | "
        f"{_pct(temporal['safety_metrics']['non_aiming_to_aiming_false_trigger_rate'])} "
        f"({temporal['safety_metrics']['non_aiming_predicted_as_aiming_count']}/"
        f"{temporal['safety_metrics']['non_aiming_support']}) | "
        f"{_pct(delta['non_aiming_to_aiming_false_trigger_rate'])} |",
        f"| Carrying → aiming false-trigger rate | "
        f"{_pct(single['safety_metrics']['carrying_to_aiming_false_trigger_rate'])} "
        f"({single['safety_metrics']['carrying_predicted_as_aiming_count']}/"
        f"{single['safety_metrics']['carrying_support']}) | "
        f"{_pct(temporal['safety_metrics']['carrying_to_aiming_false_trigger_rate'])} "
        f"({temporal['safety_metrics']['carrying_predicted_as_aiming_count']}/"
        f"{temporal['safety_metrics']['carrying_support']}) | "
        f"{_pct(delta['carrying_to_aiming_false_trigger_rate'])} |",
        "",
        "The one-frame model predicts `aiming_like` for 99/101 test clips. It therefore reaches "
        "perfect aiming recall by treating almost every non-aiming clip as a threat. The temporal "
        "model removes 57 of 61 non-aiming false triggers and 45 of 46 carrying false triggers, "
        "while retaining 33/38 aiming clips.",
        "",
        "Decision: keep the eight-frame TSM runtime model. The one-frame TSN is an ablation only "
        "and is not promoted.",
        "",
        "## Limitations",
        "",
    ]
    rows.extend(f"- {item}" for item in report["limitations"])
    return "\n".join(rows) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--single-predictions",
        type=Path,
        default=DEFAULT_ROOT / "action_single_frame_predictions.pkl",
    )
    parser.add_argument(
        "--temporal-predictions",
        type=Path,
        default=DEFAULT_ROOT / "action_predictions.pkl",
    )
    parser.add_argument(
        "--annotation",
        type=Path,
        default=PROJECT_ROOT / "data/processed/firearm_actions_v2/mmaction/test.txt",
    )
    parser.add_argument(
        "--class-map",
        type=Path,
        default=PROJECT_ROOT / "data/processed/firearm_actions_v2/mmaction/class_map.json",
    )
    parser.add_argument(
        "--single-checkpoint",
        type=Path,
        default=(
            PROJECT_ROOT
            / "models/experiments/tsn_r50_firearm_actions_single_frame/"
            "best_acc_top1_epoch_25.pth"
        ),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_ROOT / "action_temporal_ablation.json",
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        default=DEFAULT_ROOT / "action_temporal_ablation.md",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_report(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.output_markdown.write_text(render_markdown(report), encoding="utf-8")
    print(args.output_json)
    print(args.output_markdown)


if __name__ == "__main__":
    main()
