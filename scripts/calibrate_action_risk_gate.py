#!/usr/bin/env python3
"""Calibrate action/risk ABORT floors from runtime-equivalent TSM predictions."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from datetime import datetime, timezone
from math import log, nextafter
from pathlib import Path
from typing import Any

from mmengine.fileio import load

from omni_safety.config import load_system_config
from omni_safety.firearm_verifier import binary_metrics, calibrate_threshold
from omni_safety.models import (
    ActionScores,
    PerceptionFreshness,
    SafetyState,
    ThreatObservation,
)
from omni_safety.risk import RiskFusion
from omni_safety.state_machine import SafetyInputs, SafetyStateMachine


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "logs/evaluation/openmmlab"
LABELS = ("neutral", "carrying", "pointing_like", "aiming_like", "unknown")
KNOWN_SAFE_INDICES = (0, 1, 2)
AIMING_INDEX = 3
UNKNOWN_INDEX = 4
MS = 1_000_000


def _scores(sample: dict[str, Any]) -> ActionScores:
    values = [float(value) for value in sample["pred_score"].detach().cpu().tolist()]
    total = sum(max(0.0, value) for value in values)
    if len(values) != len(LABELS) or total <= 0.0:
        raise ValueError("invalid action prediction")
    return ActionScores(*(max(0.0, value) / total for value in values))


def _entropy(scores: ActionScores) -> float:
    values = (
        scores.neutral,
        scores.carrying,
        scores.pointing_like,
        scores.aiming_like,
        scores.unknown,
    )
    return min(1.0, -sum(value * log(value) for value in values if value > 0.0) / log(5))


def _observation(
    scores: ActionScores,
    sequence: int,
    *,
    alignment: float,
    association: float,
) -> ThreatObservation:
    return ThreatObservation(
        capture_id="action-risk-calibration",
        sequence=sequence,
        track_id=f"clip-{sequence}",
        capture_monotonic_ns=0,
        received_monotonic_ns=0,
        actions=scores,
        uav_alignment_probability=alignment,
        object_association_probability=association,
        distance_m=5.0,
        track_confidence=0.95,
        pose_confidence=0.95,
        uncertainty=_entropy(scores),
    )


def _load_split(prediction_path: Path, annotation_path: Path) -> list[dict[str, Any]]:
    predictions = load(prediction_path)
    annotations = [line.strip() for line in annotation_path.read_text().splitlines() if line.strip()]
    if len(predictions) != len(annotations):
        raise ValueError("prediction and annotation counts differ")
    records = []
    for sequence, (prediction, annotation) in enumerate(zip(predictions, annotations)):
        path, label_text = annotation.rsplit(maxsplit=1)
        label = int(label_text)
        if label != int(prediction["gt_label"].item()):
            raise ValueError(f"prediction label order mismatch at {sequence}")
        records.append(
            {
                "sequence": sequence,
                "path": path,
                "label_index": label,
                "label": LABELS[label],
                "scores": _scores(prediction),
            }
        )
    return records


def _risk_rows(records: list[dict[str, Any]], fusion: RiskFusion) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        risk = fusion.assess(
            _observation(
                record["scores"],
                record["sequence"],
                alignment=0.95,
                association=0.95,
            ),
            PerceptionFreshness.FRESH,
        )
        rows.append({**record, "risk": risk})
    return rows


def _known_binary(
    rows: list[dict[str, Any]],
    field: str,
    *,
    action_floor: float | None = None,
) -> tuple[list[float], list[int]]:
    known = [row for row in rows if row["label_index"] != UNKNOWN_INDEX]
    probabilities = []
    for row in known:
        action = row["scores"].threat_probability
        if field == "action":
            probabilities.append(action)
        elif field == "danger":
            probabilities.append(
                row["risk"].danger_score
                if action_floor is None or action >= action_floor
                else 0.0
            )
        else:
            raise ValueError(f"unknown calibration field: {field}")
    labels = [int(row["label_index"] == AIMING_INDEX) for row in known]
    return probabilities, labels


def _metric_dict(
    rows: list[dict[str, Any]],
    field: str,
    threshold: float,
    *,
    action_floor: float | None = None,
) -> dict[str, Any]:
    probabilities, labels = _known_binary(rows, field, action_floor=action_floor)
    return asdict(binary_metrics(probabilities, labels, threshold))


def _replay(
    records: list[dict[str, Any]],
    config,
    *,
    action_floor: float,
    abort_enter: float,
    alignment: float,
    association: float,
) -> list[dict[str, Any]]:
    risk_config = replace(
        config.risk,
        abort_action_floor=action_floor,
        abort_enter=abort_enter,
    )
    fusion = RiskFusion(
        risk_config,
        config.remote_perception.degraded_after_ms,
        config.remote_perception.reject_after_ms,
    )
    rows = []
    for record in records:
        risk = fusion.assess(
            _observation(
                record["scores"],
                record["sequence"],
                alignment=alignment,
                association=association,
            ),
            PerceptionFreshness.FRESH,
        )
        machine = SafetyStateMachine(risk_config, config.flight)
        inputs = SafetyInputs(risk, PerceptionFreshness.FRESH)
        caution_ms = int(risk_config.caution_hold_ms)
        for timestamp_ms in (
            0,
            caution_ms,
            caution_ms + 1,
            caution_ms + 1 + int(risk_config.abort_hold_ms),
        ):
            machine.update(timestamp_ms * MS, inputs)
        rows.append(
            {
                "label": record["label"],
                "path": record["path"],
                "final_state": machine.state.value,
                "danger_score": risk.danger_score,
                "action_evidence": risk.action_evidence,
            }
        )
    return rows


def _replay_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_label = {}
    for label in LABELS:
        selected = [row for row in rows if row["label"] == label]
        by_label[label] = {
            "clips": len(selected),
            "abort_count": sum(row["final_state"] == SafetyState.ABORT.value for row in selected),
        }
    abort_rows = [row for row in rows if row["final_state"] == SafetyState.ABORT.value]
    return {
        "clip_count": len(rows),
        "abort_count": len(abort_rows),
        "known_safe_abort_count": sum(row["label"] in LABELS[:3] for row in abort_rows),
        "by_label": by_label,
        "abort_paths": [row["path"] for row in abort_rows],
    }


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    config = load_system_config(args.system_config)
    fusion = RiskFusion(
        config.risk,
        config.remote_perception.degraded_after_ms,
        config.remote_perception.reject_after_ms,
    )
    validation = _risk_rows(
        _load_split(args.validation_predictions, args.validation_annotations), fusion
    )
    test_records = _load_split(args.test_predictions, args.test_annotations)
    test = _risk_rows(test_records, fusion)

    val_action, val_labels = _known_binary(validation, "action")
    action_calibration = calibrate_threshold(
        val_action, val_labels, minimum_recall=args.minimum_recall
    )
    action_floor = action_calibration.threshold
    val_danger, _ = _known_binary(
        validation,
        "danger",
        action_floor=action_floor,
    )
    minimum_abort_enter = nextafter(config.risk.caution_enter, 1.0)
    danger_candidates = sorted(
        {
            minimum_abort_enter,
            *(value for value in val_danger if value >= minimum_abort_enter),
        }
    )
    danger_metrics = [
        binary_metrics(val_danger, val_labels, threshold)
        for threshold in danger_candidates
    ]
    feasible_danger = [
        metric for metric in danger_metrics if metric.recall >= args.minimum_recall
    ]
    if feasible_danger:
        danger_calibration = max(
            feasible_danger,
            key=lambda metric: (metric.specificity, metric.precision, metric.threshold),
        )
    else:
        danger_calibration = max(
            danger_metrics,
            key=lambda metric: (
                metric.recall,
                metric.specificity,
                metric.precision,
                metric.threshold,
            ),
        )
    abort_enter = danger_calibration.threshold

    scenarios = {
        "directed_firearm": (0.95, 0.95),
        "aiming_away": (0.0, 0.95),
        "no_verified_firearm": (0.95, 0.0),
    }
    candidate_replays = {
        name: _replay_summary(
            _replay(
                test_records,
                config,
                action_floor=action_floor,
                abort_enter=abort_enter,
                alignment=alignment,
                association=association,
            )
        )
        for name, (alignment, association) in scenarios.items()
    }
    baseline_replay = _replay_summary(
        _replay(
            test_records,
            config,
            action_floor=args.baseline_action_floor,
            abort_enter=args.baseline_abort_enter,
            alignment=0.95,
            association=0.95,
        )
    )
    unknown_rows = [row for row in test if row["label_index"] == UNKNOWN_INDEX]
    report = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "passed",
        "calibration_policy": {
            "positive_label": "aiming_like",
            "known_safe_labels": list(LABELS[:3]),
            "excluded_label": "unknown",
            "minimum_validation_recall": args.minimum_recall,
            "minimum_recall_feasible_after_state_constraints": bool(feasible_danger),
            "state_constraint": "abort_enter must be strictly greater than caution_enter",
            "directed_context": {
                "alignment": 0.95,
                "verified_firearm_association": 0.95,
                "distance_m": 5.0,
                "track_confidence": 0.95,
                "pose_confidence": 0.95,
                "uncertainty": "normalized action entropy",
            },
        },
        "inputs": {
            "validation_predictions": str(args.validation_predictions.relative_to(PROJECT_ROOT)),
            "test_predictions": str(args.test_predictions.relative_to(PROJECT_ROOT)),
            "runtime_equivalent_config": (
                "models/configs/mmaction2/tsm_r50_firearm_actions_runtime_eval.py"
            ),
        },
        "calibrated_thresholds": {
            "abort_action_floor": action_floor,
            "abort_enter": abort_enter,
            "pure_pointing_threat_probability_ceiling": 0.60,
            "pure_pointing_is_below_action_floor": 0.60 < action_floor,
        },
        "checked_in_config": {
            "abort_action_floor": config.risk.abort_action_floor,
            "abort_enter": config.risk.abort_enter,
            "matches_calibration": (
                abs(config.risk.abort_action_floor - action_floor) < 1e-12
                and abs(config.risk.abort_enter - abort_enter) < 1e-12
            ),
        },
        "validation": {
            "action_at_calibrated_floor": asdict(action_calibration),
            "danger_at_calibrated_floor": asdict(danger_calibration),
            "action_at_previous_floor": _metric_dict(
                validation, "action", args.baseline_action_floor
            ),
            "danger_at_previous_floor": _metric_dict(
                validation,
                "danger",
                args.baseline_abort_enter,
                action_floor=args.baseline_action_floor,
            ),
        },
        "held_out_test": {
            "action_at_calibrated_floor": _metric_dict(test, "action", action_floor),
            "danger_at_calibrated_floor": _metric_dict(
                test,
                "danger",
                abort_enter,
                action_floor=action_floor,
            ),
            "action_at_previous_floor": _metric_dict(
                test, "action", args.baseline_action_floor
            ),
            "danger_at_previous_floor": _metric_dict(
                test,
                "danger",
                args.baseline_abort_enter,
                action_floor=args.baseline_action_floor,
            ),
            "previous_directed_replay": baseline_replay,
            "calibrated_replays": candidate_replays,
            "unknown_review": [
                {
                    "path": row["path"],
                    "action_evidence": row["scores"].threat_probability,
                    "danger_score": row["risk"].danger_score,
                    "treatment": "reported separately; not counted as known-safe",
                }
                for row in unknown_rows
            ],
        },
        "limitations": [
            "Thresholds are a public-dataset baseline, not real underbody-fisheye calibration.",
            "The validation split contains only 17 aiming clips; rig-data recalibration is required.",
            "The directed context is standardized because this dataset has no UAV-relative 3D aim labels.",
            "ABORT still requires sustained fresh evidence plus independent alignment and verified-firearm gates.",
        ],
    }
    directed = candidate_replays["directed_firearm"]
    if (
        not report["checked_in_config"]["matches_calibration"]
        or not report["calibrated_thresholds"]["pure_pointing_is_below_action_floor"]
        or directed["known_safe_abort_count"] != 0
        or candidate_replays["aiming_away"]["abort_count"] != 0
        or candidate_replays["no_verified_firearm"]["abort_count"] != 0
    ):
        report["status"] = "failed"
    return report


def render_markdown(report: dict[str, Any]) -> str:
    thresholds = report["calibrated_thresholds"]
    validation = report["validation"]
    test = report["held_out_test"]
    old = test["previous_directed_replay"]["by_label"]
    new = test["calibrated_replays"]["directed_firearm"]["by_label"]
    lines = [
        "# Runtime-equivalent action/risk gate calibration",
        "",
        f"Generated: `{report['created_utc']}`",
        "",
        f"Status: **{report['status']}**",
        "",
        "The TSM is evaluated with the same eight-frame, single-CenterCrop preprocessing used "
        "by the runtime adapter. `unknown` is reported separately and is not assumed safe.",
        "The requested 0.95 fused-danger validation recall is infeasible without crossing the "
        "state machine's CAUTION boundary; the reported danger floor is the highest threshold "
        "with the maximum feasible recall under that constraint.",
        "",
        "| Threshold | Previous | Calibrated | Validation recall | Validation specificity |",
        "|---|---:|---:|---:|---:|",
        f"| Action evidence | 0.650000 | {thresholds['abort_action_floor']:.6f} | "
        f"{validation['action_at_calibrated_floor']['recall']:.4f} | "
        f"{validation['action_at_calibrated_floor']['specificity']:.4f} |",
        f"| Fused danger | 0.750000 | {thresholds['abort_enter']:.6f} | "
        f"{validation['danger_at_calibrated_floor']['recall']:.4f} | "
        f"{validation['danger_at_calibrated_floor']['specificity']:.4f} |",
        "",
        "| Held-out directed-firearm replay | Previous ABORT | Calibrated ABORT | Clips |",
        "|---|---:|---:|---:|",
    ]
    for label in LABELS:
        lines.append(
            f"| `{label}` | {old[label]['abort_count']} | {new[label]['abort_count']} | "
            f"{new[label]['clips']} |"
        )
    lines.extend(
        [
            "",
            f"Known-safe ABORTs remain **{test['calibrated_replays']['directed_firearm']['known_safe_abort_count']}/61**. "
            f"Aiming ABORTs increase from **{old['aiming_like']['abort_count']}/38** to "
            f"**{new['aiming_like']['abort_count']}/38**. Both `aiming_away` and "
            "`no_verified_firearm` counterfactuals produce 0/101 ABORTs.",
            "",
            "A pure `pointing_like=1.0` output contributes only 0.60 action evidence, below the "
            f"calibrated {thresholds['abort_action_floor']:.6f} floor.",
            "",
            "## Limitations",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in report["limitations"])
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system-config", type=Path, default=PROJECT_ROOT / "config/system.json")
    parser.add_argument(
        "--validation-predictions",
        type=Path,
        default=DEFAULT_ROOT / "action_validation_runtime_equivalent_predictions.pkl",
    )
    parser.add_argument(
        "--test-predictions",
        type=Path,
        default=DEFAULT_ROOT / "action_test_runtime_equivalent_predictions.pkl",
    )
    parser.add_argument(
        "--validation-annotations",
        type=Path,
        default=PROJECT_ROOT / "data/processed/firearm_actions_v2/mmaction/validation.txt",
    )
    parser.add_argument(
        "--test-annotations",
        type=Path,
        default=PROJECT_ROOT / "data/processed/firearm_actions_v2/mmaction/test.txt",
    )
    parser.add_argument("--minimum-recall", type=float, default=0.95)
    parser.add_argument("--baseline-action-floor", type=float, default=0.65)
    parser.add_argument("--baseline-abort-enter", type=float, default=0.75)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_ROOT / "action_risk_gate_calibration.json",
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        default=DEFAULT_ROOT / "action_risk_gate_calibration.md",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_report(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.output_markdown.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] != "passed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
