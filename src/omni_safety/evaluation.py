from __future__ import annotations

import json
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from statistics import mean
from typing import Mapping, Sequence

from .collection import ACTION_LABELS
from .metrics import (
    angular_error_degrees,
    binary_roc_auc,
    brier_score,
    classification_report,
    confusion_matrix,
    expected_calibration_error,
    latency_percentiles,
    multiclass_brier_score,
)


LABELS = ("neutral", "carrying", "pointing_like", "aiming_like", "unknown")
STRATIFY_FIELDS = (
    "distance_band",
    "azimuth_band",
    "elevation_band",
    "fisheye_radius_band",
    "lighting",
    "occlusion",
)


def load_prediction_records(path: str | Path, project_root: str | Path) -> tuple[dict, ...]:
    root = Path(project_root).resolve()
    candidate = Path(path).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError("prediction input must be stored inside project root")
    records = []
    for line_number, line in enumerate(candidate.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        _validate_record(record, line_number)
        records.append(record)
    if not records:
        raise ValueError("prediction file is empty")
    identifiers = [record["sample_id"] for record in records]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("sample_id values must be unique")
    return tuple(records)


def evaluate_prediction_records(
    records: Sequence[Mapping[str, object]], *, split: str = "test"
) -> dict[str, object]:
    selected = [record for record in records if record["split"] == split]
    if not selected:
        raise ValueError(f"no prediction records for split {split!r}")
    truth = [str(record["truth_action"]) for record in selected]
    predicted = [str(record["predicted_action"]) for record in selected]
    report = classification_report(truth, predicted, LABELS)
    action_probabilities = [
        [float(record["action_probabilities"][label]) for label in LABELS]
        for record in selected
    ]
    label_index = {label: index for index, label in enumerate(LABELS)}
    top_confidences = [max(row) for row in action_probabilities]
    correct = [expected == actual for expected, actual in zip(truth, predicted)]

    directed = [
        record for record in selected if record.get("truth_uav_directed") is not None
    ]
    directed_probabilities = [
        float(record["uav_directed_probability"]) for record in directed
    ]
    directed_targets = [bool(record["truth_uav_directed"]) for record in directed]
    direction_pairs = [
        (
            tuple(float(value) for value in record["predicted_direction_enu"]),
            tuple(float(value) for value in record["truth_direction_enu"]),
        )
        for record in directed
        if record.get("predicted_direction_enu") is not None
        and record.get("truth_direction_enu") is not None
    ]
    angle_errors = (
        angular_error_degrees(
            [pair[0] for pair in direction_pairs], [pair[1] for pair in direction_pairs]
        )
        if direction_pairs
        else ()
    )
    angle_distribution = latency_percentiles(angle_errors)
    return {
        "schema_version": 1,
        "split": split,
        "sample_count": len(selected),
        "labels": list(LABELS),
        "action": {
            "accuracy": report["accuracy"],
            "macro_f1": report["macro_f1"],
            "per_class": {
                label: asdict(value) for label, value in report["per_class"].items()
            },
            "confusion_matrix_truth_rows": [
                list(row) for row in confusion_matrix(truth, predicted, LABELS)
            ],
            "expected_calibration_error": expected_calibration_error(
                top_confidences, correct
            ),
            "multiclass_brier_score": multiclass_brier_score(
                action_probabilities, [label_index[value] for value in truth]
            ),
        },
        "uav_direction": {
            "labeled_count": len(directed),
            "roc_auc": binary_roc_auc(directed_probabilities, directed_targets),
            "brier_score": brier_score(directed_probabilities, directed_targets),
            "expected_calibration_error": expected_calibration_error(
                [max(probability, 1.0 - probability) for probability in directed_probabilities],
                [
                    (probability >= 0.5) == target
                    for probability, target in zip(
                        directed_probabilities, directed_targets
                    )
                ],
            ),
            "angular_error_count": len(angle_errors),
            "mean_angular_error_deg": mean(angle_errors) if angle_errors else None,
            "angular_error_degrees": {
                "count": angle_distribution["count"],
                "p50": angle_distribution["p50_ms"],
                "p95": angle_distribution["p95_ms"],
                "p99": angle_distribution["p99_ms"],
                "max": angle_distribution["max_ms"],
            },
        },
        "latency": latency_percentiles(
            [float(record["latency_ms"]) for record in selected]
        ),
        "early_recognition_delay": latency_percentiles(
            [
                float(record["recognition_delay_ms"])
                for record in selected
                if record.get("recognition_delay_ms") is not None
            ]
        ),
        "stratified_action": _stratified(selected),
    }


def write_evaluation_report(
    output_path: str | Path, report: Mapping[str, object], project_root: str | Path
) -> None:
    root = Path(project_root).resolve()
    output = Path(output_path).resolve()
    allowed = (root / "logs/evaluation").resolve()
    if not output.is_relative_to(allowed):
        raise ValueError("evaluation report must be inside logs/evaluation")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)


def _stratified(records: Sequence[Mapping[str, object]]) -> dict[str, object]:
    result = {}
    for field in STRATIFY_FIELDS:
        groups: dict[str, list[Mapping[str, object]]] = {}
        for record in records:
            value = str(record.get("conditions", {}).get(field, "unreported"))
            groups.setdefault(value, []).append(record)
        result[field] = {
            value: {
                "count": len(group),
                "macro_f1": classification_report(
                    [str(item["truth_action"]) for item in group],
                    [str(item["predicted_action"]) for item in group],
                    LABELS,
                )["macro_f1"],
            }
            for value, group in sorted(groups.items())
        }
    return result


def _validate_record(record: Mapping[str, object], line_number: int) -> None:
    required = {
        "sample_id",
        "subject_id",
        "scene_id",
        "split",
        "truth_action",
        "predicted_action",
        "action_probabilities",
        "truth_uav_directed",
        "uav_directed_probability",
        "latency_ms",
        "recognition_delay_ms",
        "conditions",
    }
    missing = required - set(record)
    if missing:
        raise ValueError(f"line {line_number}: missing fields {sorted(missing)}")
    if record["split"] not in {"train", "validation", "test"}:
        raise ValueError(f"line {line_number}: invalid split")
    if record["truth_action"] not in ACTION_LABELS or record["predicted_action"] not in ACTION_LABELS:
        raise ValueError(f"line {line_number}: invalid action label")
    probabilities = record["action_probabilities"]
    if not isinstance(probabilities, Mapping) or set(probabilities) != set(LABELS):
        raise ValueError(f"line {line_number}: action probabilities need exact labels")
    values = [float(probabilities[label]) for label in LABELS]
    if not all(isfinite(value) and 0.0 <= value <= 1.0 for value in values):
        raise ValueError(f"line {line_number}: invalid action probability")
    if abs(sum(values) - 1.0) > 1e-4:
        raise ValueError(f"line {line_number}: action probabilities must sum to one")
    direction_probability = float(record["uav_directed_probability"])
    latency = float(record["latency_ms"])
    if not isfinite(direction_probability) or not 0.0 <= direction_probability <= 1.0:
        raise ValueError(f"line {line_number}: invalid direction probability")
    if not isfinite(latency) or latency < 0.0:
        raise ValueError(f"line {line_number}: invalid latency")
    recognition_delay = record.get("recognition_delay_ms")
    if recognition_delay is not None and (
        not isfinite(float(recognition_delay)) or float(recognition_delay) < 0.0
    ):
        raise ValueError(f"line {line_number}: invalid recognition delay")
    for field in ("predicted_direction_enu", "truth_direction_enu"):
        vector = record.get(field)
        if vector is not None and (
            not isinstance(vector, list)
            or len(vector) != 3
            or not all(isfinite(float(value)) for value in vector)
        ):
            raise ValueError(f"line {line_number}: invalid {field}")
