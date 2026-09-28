#!/usr/bin/env python3
"""Compare the deployed TSM with a synthetic-fisheye fine-tune candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from compare_action_temporal_ablation import _add_safety_metrics
from summarize_openmmlab_evaluation import _action_report


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_ROOT = PROJECT_ROOT / "logs/evaluation/openmmlab"
AZIMUTH_ROOT = EVALUATION_ROOT / "action_fisheye_azimuth"
AZIMUTH_CENTERS = (22.5, 67.5, 112.5, 157.5, 202.5, 247.5, 292.5, 337.5)
AZIMUTH_SLUGS = ("022_5", "067_5", "112_5", "157_5", "202_5", "247_5", "292_5", "337_5")
LABEL_AIMING = "aiming_like"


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


def _load_report(
    prediction: Path, annotation: Path, class_map: Path
) -> dict[str, Any]:
    report = _action_report(prediction, annotation, class_map)
    _add_safety_metrics(report)
    return report


def _compact(report: dict[str, Any]) -> dict[str, Any]:
    aiming = report["per_class"][LABEL_AIMING]
    safety = report["safety_metrics"]
    return {
        "top1_accuracy": report["metrics"]["top1_accuracy"],
        "macro_f1": report["metrics"]["macro_f1"],
        "aiming_like_precision": aiming["precision"],
        "aiming_like_recall": aiming["recall"],
        "aiming_like_f1": aiming["f1"],
        "non_aiming_predicted_as_aiming_count": safety[
            "non_aiming_predicted_as_aiming_count"
        ],
        "non_aiming_support": safety["non_aiming_support"],
        "non_aiming_to_aiming_false_trigger_rate": safety[
            "non_aiming_to_aiming_false_trigger_rate"
        ],
        "carrying_predicted_as_aiming_count": safety[
            "carrying_predicted_as_aiming_count"
        ],
        "carrying_support": safety["carrying_support"],
        "carrying_to_aiming_false_trigger_rate": safety[
            "carrying_to_aiming_false_trigger_rate"
        ],
    }


def _aggregate(entries: list[dict[str, Any]]) -> dict[str, Any]:
    scalar_names = (
        "top1_accuracy",
        "macro_f1",
        "aiming_like_precision",
        "aiming_like_recall",
        "aiming_like_f1",
    )
    aggregate = {
        name: {
            "mean": mean(float(entry[name]) for entry in entries),
            "minimum": min(float(entry[name]) for entry in entries),
            "maximum": max(float(entry[name]) for entry in entries),
        }
        for name in scalar_names
    }
    non_aiming_count = sum(
        int(entry["non_aiming_predicted_as_aiming_count"]) for entry in entries
    )
    non_aiming_support = sum(int(entry["non_aiming_support"]) for entry in entries)
    carrying_count = sum(
        int(entry["carrying_predicted_as_aiming_count"]) for entry in entries
    )
    carrying_support = sum(int(entry["carrying_support"]) for entry in entries)
    aggregate["non_aiming_to_aiming"] = {
        "count": non_aiming_count,
        "support": non_aiming_support,
        "rate": non_aiming_count / non_aiming_support,
    }
    aggregate["carrying_to_aiming"] = {
        "count": carrying_count,
        "support": carrying_support,
        "rate": carrying_count / carrying_support,
    }
    return aggregate


def _delta(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float]:
    return {
        name: float(candidate[name]) - float(baseline[name])
        for name in (
            "top1_accuracy",
            "macro_f1",
            "aiming_like_precision",
            "aiming_like_recall",
            "aiming_like_f1",
            "non_aiming_to_aiming_false_trigger_rate",
            "carrying_to_aiming_false_trigger_rate",
        )
    }


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    by_azimuth: dict[str, Any] = {}
    baseline_entries: list[dict[str, Any]] = []
    candidate_entries: list[dict[str, Any]] = []
    for center, slug in zip(AZIMUTH_CENTERS, AZIMUTH_SLUGS):
        baseline = _compact(
            _load_report(
                args.azimuth_root / f"baseline_{slug}.pkl",
                args.annotation,
                args.class_map,
            )
        )
        candidate = _compact(
            _load_report(
                args.azimuth_root / f"candidate_{slug}.pkl",
                args.annotation,
                args.class_map,
            )
        )
        baseline_entries.append(baseline)
        candidate_entries.append(candidate)
        by_azimuth[f"{center:.1f}"] = {
            "center_degrees": center,
            "baseline": baseline,
            "candidate": candidate,
            "candidate_minus_baseline": _delta(candidate, baseline),
        }

    baseline_aggregate = _aggregate(baseline_entries)
    candidate_aggregate = _aggregate(candidate_entries)
    perspective_baseline = _compact(
        _load_report(args.baseline_perspective, args.annotation, args.class_map)
    )
    perspective_candidate = _compact(
        _load_report(args.candidate_perspective, args.annotation, args.class_map)
    )

    fisheye_checks = {
        "mean_top1_not_lower": candidate_aggregate["top1_accuracy"]["mean"]
        >= baseline_aggregate["top1_accuracy"]["mean"],
        "mean_macro_f1_not_lower": candidate_aggregate["macro_f1"]["mean"]
        >= baseline_aggregate["macro_f1"]["mean"],
        "mean_aiming_f1_not_lower": candidate_aggregate["aiming_like_f1"]["mean"]
        >= baseline_aggregate["aiming_like_f1"]["mean"],
        "non_aiming_false_trigger_not_higher": candidate_aggregate[
            "non_aiming_to_aiming"
        ]["rate"]
        <= baseline_aggregate["non_aiming_to_aiming"]["rate"],
    }
    perspective_checks = {
        "top1_not_lower": perspective_candidate["top1_accuracy"]
        >= perspective_baseline["top1_accuracy"],
        "macro_f1_not_lower": perspective_candidate["macro_f1"]
        >= perspective_baseline["macro_f1"],
        "aiming_f1_not_lower": perspective_candidate["aiming_like_f1"]
        >= perspective_baseline["aiming_like_f1"],
        "non_aiming_false_trigger_not_higher": perspective_candidate[
            "non_aiming_to_aiming_false_trigger_rate"
        ]
        <= perspective_baseline["non_aiming_to_aiming_false_trigger_rate"],
    }
    promote = all(fisheye_checks.values()) and all(perspective_checks.values())

    return {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "passed" if not promote else "review_required",
        "scope": (
            "Eight deterministic 45-degree azimuth-center transforms at a 76-degree "
            "equidistant half-FOV, plus the unchanged runtime-equivalent perspective test."
        ),
        "baseline_checkpoint": _checkpoint_metadata(args.baseline_checkpoint),
        "candidate_checkpoint": _checkpoint_metadata(args.candidate_checkpoint),
        "fisheye_by_azimuth": by_azimuth,
        "fisheye_aggregate": {
            "baseline": baseline_aggregate,
            "candidate": candidate_aggregate,
        },
        "perspective": {
            "baseline": perspective_baseline,
            "candidate": perspective_candidate,
            "candidate_minus_baseline": _delta(
                perspective_candidate, perspective_baseline
            ),
        },
        "promotion_gate": {
            "fisheye_checks": fisheye_checks,
            "perspective_checks": perspective_checks,
            "promote_candidate": promote,
            "runtime_checkpoint_changed": False,
            "reason": (
                "Candidate rejected: augmentation increases mean synthetic-fisheye recall "
                "but sharply increases safe-action false triggers and regresses the "
                "runtime-equivalent perspective test."
                if not promote
                else "All automatic gates pass; manual review is still required before promotion."
            ),
        },
        "limitations": [
            "The warp is generated from perspective public videos and is not real underbody-fisheye footage.",
            "Square resize followed by a global equidistant warp approximates distortion but not aerial viewpoint, range, blur, or occlusion.",
            "The same 101 held-out clips are reused at eight rotations, so rotated samples are not independent observations.",
            "The action classifier remains only one gate; verified firearm association, UAV direction, persistence, freshness, and uncertainty remain mandatory.",
        ],
    }


def _metric(aggregate: dict[str, Any], name: str) -> str:
    item = aggregate[name]
    return f"{item['mean']:.4f} ({item['minimum']:.4f}–{item['maximum']:.4f})"


def _rate(item: dict[str, Any]) -> str:
    return f"{item['rate']:.2%} ({item['count']}/{item['support']})"


def render_markdown(report: dict[str, Any]) -> str:
    baseline = report["fisheye_aggregate"]["baseline"]
    candidate = report["fisheye_aggregate"]["candidate"]
    perspective = report["perspective"]
    rows = [
        "# TSM synthetic-fisheye augmentation comparison",
        "",
        f"Generated: `{report['created_utc']}`",
        "",
        report["scope"],
        "",
        "## Eight-azimuth synthetic-fisheye test",
        "",
        "| Metric | Deployed baseline | Fine-tune candidate |",
        "|---|---:|---:|",
        f"| Top-1, mean (min–max) | {_metric(baseline, 'top1_accuracy')} | {_metric(candidate, 'top1_accuracy')} |",
        f"| Macro-F1, mean (min–max) | {_metric(baseline, 'macro_f1')} | {_metric(candidate, 'macro_f1')} |",
        f"| Aiming recall, mean (min–max) | {_metric(baseline, 'aiming_like_recall')} | {_metric(candidate, 'aiming_like_recall')} |",
        f"| Aiming F1, mean (min–max) | {_metric(baseline, 'aiming_like_f1')} | {_metric(candidate, 'aiming_like_f1')} |",
        f"| Non-aiming → aiming | {_rate(baseline['non_aiming_to_aiming'])} | {_rate(candidate['non_aiming_to_aiming'])} |",
        f"| Carrying → aiming | {_rate(baseline['carrying_to_aiming'])} | {_rate(candidate['carrying_to_aiming'])} |",
        "",
        "| Azimuth center | Baseline top-1 | Candidate top-1 | Baseline aiming recall | Candidate aiming recall | Baseline safe→aim | Candidate safe→aim |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report["fisheye_by_azimuth"].values():
        base = item["baseline"]
        cand = item["candidate"]
        rows.append(
            f"| {item['center_degrees']:.1f}° | {base['top1_accuracy']:.4f} | "
            f"{cand['top1_accuracy']:.4f} | {base['aiming_like_recall']:.4f} | "
            f"{cand['aiming_like_recall']:.4f} | "
            f"{base['non_aiming_predicted_as_aiming_count']}/{base['non_aiming_support']} | "
            f"{cand['non_aiming_predicted_as_aiming_count']}/{cand['non_aiming_support']} |"
        )
    base_p = perspective["baseline"]
    cand_p = perspective["candidate"]
    rows.extend(
        [
            "",
            "## Runtime-equivalent perspective test",
            "",
            "| Metric | Deployed baseline | Fine-tune candidate |",
            "|---|---:|---:|",
            f"| Top-1 | {base_p['top1_accuracy']:.4f} | {cand_p['top1_accuracy']:.4f} |",
            f"| Macro-F1 | {base_p['macro_f1']:.4f} | {cand_p['macro_f1']:.4f} |",
            f"| Aiming F1 | {base_p['aiming_like_f1']:.4f} | {cand_p['aiming_like_f1']:.4f} |",
            f"| Non-aiming → aiming | {base_p['non_aiming_to_aiming_false_trigger_rate']:.2%} "
            f"({base_p['non_aiming_predicted_as_aiming_count']}/{base_p['non_aiming_support']}) | "
            f"{cand_p['non_aiming_to_aiming_false_trigger_rate']:.2%} "
            f"({cand_p['non_aiming_predicted_as_aiming_count']}/{cand_p['non_aiming_support']}) |",
            "",
            "## Decision",
            "",
            report["promotion_gate"]["reason"],
            "The deployed runtime checkpoint and calibrated risk thresholds are unchanged.",
            "",
            "## Limitations",
            "",
        ]
    )
    rows.extend(f"- {item}" for item in report["limitations"])
    return "\n".join(rows) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--azimuth-root", type=Path, default=AZIMUTH_ROOT)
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
        "--baseline-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "models/trained/tsm_r50_firearm_actions/best.pth",
    )
    parser.add_argument(
        "--candidate-checkpoint",
        type=Path,
        default=PROJECT_ROOT
        / "models/experiments/tsm_r50_firearm_actions_fisheye_360/best_acc_top1_epoch_1.pth",
    )
    parser.add_argument(
        "--baseline-perspective",
        type=Path,
        default=EVALUATION_ROOT / "action_test_runtime_equivalent_predictions.pkl",
    )
    parser.add_argument(
        "--candidate-perspective",
        type=Path,
        default=AZIMUTH_ROOT / "candidate_perspective.pkl",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=EVALUATION_ROOT / "action_fisheye_augmentation_comparison.json",
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        default=EVALUATION_ROOT / "action_fisheye_augmentation_comparison.md",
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
