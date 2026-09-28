#!/usr/bin/env python3
"""Summarize held-out OpenMMLab predictions into reproducible JSON/Markdown."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from contextlib import redirect_stdout
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from mmengine.fileio import load
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from omni_safety.metrics import (
    classification_report,
    confusion_matrix,
    expected_calibration_error,
    multiclass_brier_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "logs/evaluation/openmmlab"


def _relative(path: Path) -> str:
    return str(path.resolve().relative_to(PROJECT_ROOT))


def _mean_valid(values: np.ndarray) -> float:
    valid = values[values > -1]
    return float(np.mean(valid)) if valid.size else 0.0


def _detection_report(
    prediction_path: Path, annotation_path: Path
) -> dict[str, Any]:
    predictions = load(prediction_path)
    ground_truth = COCO(str(annotation_path))
    categories = sorted(ground_truth.loadCats(ground_truth.getCatIds()), key=lambda item: item["id"])
    category_ids = [int(item["id"]) for item in categories]
    results: list[dict[str, Any]] = []
    for sample in predictions:
        instances = sample["pred_instances"]
        boxes = instances["bboxes"].detach().cpu().numpy()
        scores = instances["scores"].detach().cpu().numpy()
        labels = instances["labels"].detach().cpu().numpy()
        if not (len(boxes) == len(scores) == len(labels)):
            raise ValueError("detection prediction arrays have different lengths")
        for box, score, label in zip(boxes, scores, labels):
            label_index = int(label)
            if label_index < 0 or label_index >= len(category_ids):
                raise ValueError(f"prediction label {label_index} has no COCO category")
            x1, y1, x2, y2 = (float(value) for value in box)
            results.append(
                {
                    "image_id": int(sample["img_id"]),
                    "category_id": category_ids[label_index],
                    "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                    "score": float(score),
                }
            )

    expected_count = len(ground_truth.getImgIds())
    count_matches = len(predictions) == expected_count
    if not count_matches:
        raise ValueError(
            f"{prediction_path.name}: {len(predictions)} predictions for {expected_count} images"
        )
    evaluated = COCOeval(ground_truth, ground_truth.loadRes(results), "bbox")
    evaluated.params.imgIds = sorted(ground_truth.getImgIds())
    evaluated.evaluate()
    evaluated.accumulate()
    evaluated.summarize()
    stats = evaluated.stats
    precision = evaluated.eval["precision"]
    recall = evaluated.eval["recall"]
    iou50_index = int(np.argmin(np.abs(evaluated.params.iouThrs - 0.5)))

    per_class: dict[str, Any] = {}
    for category_index, category in enumerate(categories):
        category_id = int(category["id"])
        per_class[str(category["name"])] = {
            "category_id": category_id,
            "annotation_count": len(ground_truth.getAnnIds(catIds=[category_id])),
            "ap_50_95": _mean_valid(precision[:, :, category_index, 0, -1]),
            "ap_50": _mean_valid(precision[iou50_index, :, category_index, 0, -1]),
            "ar_50_95_max100": _mean_valid(recall[:, category_index, 0, -1]),
        }

    images = ground_truth.dataset.get("images", [])
    azimuth_groups: dict[int, list[int]] = {}
    for image in images:
        band = image.get("azimuth_band_45deg")
        if isinstance(band, int) and 0 <= band < 8:
            azimuth_groups.setdefault(band, []).append(int(image["id"]))
    stratified_azimuth = {}
    if azimuth_groups:
        if set(azimuth_groups) != set(range(8)):
            raise ValueError("fisheye evaluation does not cover all eight azimuth bands")
        result_api = ground_truth.loadRes(results)
        for band, image_ids in sorted(azimuth_groups.items()):
            subset = COCOeval(ground_truth, result_api, "bbox")
            subset.params.imgIds = sorted(image_ids)
            with redirect_stdout(io.StringIO()):
                subset.evaluate()
                subset.accumulate()
                subset.summarize()
            stratified_azimuth[str(band)] = {
                "start_deg": band * 45,
                "end_deg": (band + 1) * 45,
                "image_count": len(image_ids),
                "bbox_mAP_50_95": float(subset.stats[0]),
                "bbox_mAP_50": float(subset.stats[1]),
                "bbox_AR_max100": float(subset.stats[8]),
            }

    return {
        "annotation_file": _relative(annotation_path),
        "prediction_file": _relative(prediction_path),
        "image_count": expected_count,
        "prediction_count": len(predictions),
        "count_matches": count_matches,
        "metrics": {
            "bbox_mAP_50_95": float(stats[0]),
            "bbox_mAP_50": float(stats[1]),
            "bbox_mAP_75": float(stats[2]),
            "bbox_mAP_small": float(stats[3]),
            "bbox_mAP_medium": float(stats[4]),
            "bbox_mAP_large": float(stats[5]),
            "bbox_AR_max1": float(stats[6]),
            "bbox_AR_max10": float(stats[7]),
            "bbox_AR_max100": float(stats[8]),
        },
        "per_class": per_class,
        "stratified_azimuth_45deg": stratified_azimuth,
    }


def _action_report(prediction_path: Path, annotation_path: Path, class_map_path: Path) -> dict[str, Any]:
    predictions = load(prediction_path)
    class_map = json.loads(class_map_path.read_text(encoding="utf-8"))
    labels = [name for name, _ in sorted(class_map.items(), key=lambda item: item[1])]
    truth_indices = [int(item["gt_label"].item()) for item in predictions]
    predicted_indices = [int(item["pred_label"].item()) for item in predictions]
    probability_rows = [
        [float(value) for value in item["pred_score"].detach().cpu().tolist()]
        for item in predictions
    ]
    if any(index < 0 or index >= len(labels) for index in truth_indices + predicted_indices):
        raise ValueError("action prediction contains an undeclared class index")
    truth = [labels[index] for index in truth_indices]
    predicted = [labels[index] for index in predicted_indices]
    expected_count = sum(
        bool(line.strip()) for line in annotation_path.read_text(encoding="utf-8").splitlines()
    )
    count_matches = len(predictions) == expected_count
    if not count_matches:
        raise ValueError(
            f"{prediction_path.name}: {len(predictions)} predictions for {expected_count} clips"
        )
    metrics = classification_report(truth, predicted, labels)
    confidences = [max(row) for row in probability_rows]
    correct = [expected == actual for expected, actual in zip(truth, predicted)]
    return {
        "annotation_file": _relative(annotation_path),
        "prediction_file": _relative(prediction_path),
        "class_map_file": _relative(class_map_path),
        "clip_count": expected_count,
        "prediction_count": len(predictions),
        "count_matches": count_matches,
        "labels": labels,
        "metrics": {
            "top1_accuracy": float(metrics["accuracy"]),
            "macro_f1": float(metrics["macro_f1"]),
            "expected_calibration_error_10_bins": expected_calibration_error(
                confidences, correct
            ),
            "multiclass_brier_score": multiclass_brier_score(
                probability_rows, truth_indices
            ),
        },
        "per_class": {
            label: asdict(value) for label, value in metrics["per_class"].items()
        },
        "confusion_matrix_truth_rows": [
            list(row) for row in confusion_matrix(truth, predicted, labels)
        ],
    }


def _checkpoint_report(directory: Path) -> dict[str, Any]:
    checkpoint = directory / "best.pth"
    metadata_path = directory / "best.pth.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    size = checkpoint.stat().st_size
    verified = digest == metadata["sha256"] and size == metadata["size_bytes"]
    if not verified:
        raise ValueError(f"checkpoint metadata mismatch: {checkpoint}")
    return {
        "checkpoint": _relative(checkpoint),
        "metadata": _relative(metadata_path),
        "source_checkpoint": metadata["source_checkpoint"],
        "size_bytes": size,
        "sha256": digest,
        "verified": verified,
    }


def build_report(output_root: Path) -> dict[str, Any]:
    output_root = output_root.resolve()
    if not output_root.is_relative_to(PROJECT_ROOT / "logs/evaluation"):
        raise ValueError("output root must be inside logs/evaluation")
    report = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "checkpoints": {
            "detector": _checkpoint_report(
                PROJECT_ROOT / "models/trained/rtmdet_tiny_youtube_gdd"
            ),
            "action": _checkpoint_report(
                PROJECT_ROOT / "models/trained/tsm_r50_firearm_actions"
            ),
        },
        "detector_perspective": _detection_report(
            output_root / "detector_perspective_predictions.pkl",
            PROJECT_ROOT / "data/processed/youtube_gdd/coco/test.json",
        ),
        "perspective_detector_on_fisheye": _detection_report(
            output_root / "perspective_detector_on_fisheye_predictions.pkl",
            PROJECT_ROOT / "data/derived/youtube_gdd_fisheye_360/coco/test.json",
        ),
        "action": _action_report(
            output_root / "action_predictions.pkl",
            PROJECT_ROOT / "data/processed/firearm_actions_v2/mmaction/test.txt",
            PROJECT_ROOT / "data/processed/firearm_actions_v2/mmaction/class_map.json",
        ),
        "interpretation": {
            "fisheye_domain_gap": (
                "The perspective-trained detector loses substantial accuracy on the "
                "deterministic fisheye transform; fisheye augmentation/direct training and "
                "real underbody-camera data remain required."
            ),
            "deployment_status": (
                "Research baseline only; this report does not establish real-flight readiness."
            ),
        },
    }
    fisheye_predictions = output_root / "fisheye_detector_on_fisheye_predictions.pkl"
    if fisheye_predictions.is_file():
        report["checkpoints"]["fisheye_detector"] = _checkpoint_report(
            PROJECT_ROOT / "models/trained/rtmdet_tiny_youtube_gdd_fisheye_360"
        )
        report["fisheye_detector_on_fisheye"] = _detection_report(
            fisheye_predictions,
            PROJECT_ROOT / "data/derived/youtube_gdd_fisheye_360/coco/test.json",
        )
        baseline_map = report["perspective_detector_on_fisheye"]["metrics"][
            "bbox_mAP_50_95"
        ]
        trained_map = report["fisheye_detector_on_fisheye"]["metrics"][
            "bbox_mAP_50_95"
        ]
        report["interpretation"]["fisheye_domain_gap"] = (
            "The perspective-trained detector loses substantial accuracy on the "
            "deterministic fisheye transform. A direct synthetic-fisheye training "
            "comparison is included, but real underbody-camera data remain required."
        )
        report["interpretation"]["fisheye_training_map_delta"] = (
            trained_map - baseline_map
        )
    return report


def _markdown(report: dict[str, Any]) -> str:
    perspective = report["detector_perspective"]
    fisheye = report["perspective_detector_on_fisheye"]
    action = report["action"]
    rows = [
        "# OpenMMLab held-out evaluation",
        "",
        f"Generated: `{report['created_utc']}`",
        "",
        "| Evaluation | Samples | Primary metric | Value |",
        "|---|---:|---|---:|",
        f"| Perspective detector | {perspective['image_count']} | bbox mAP 50:95 | {perspective['metrics']['bbox_mAP_50_95']:.4f} |",
        f"| Perspective detector on fisheye | {fisheye['image_count']} | bbox mAP 50:95 | {fisheye['metrics']['bbox_mAP_50_95']:.4f} |",
        f"| TSM action classifier | {action['clip_count']} | top-1 accuracy | {action['metrics']['top1_accuracy']:.4f} |",
        f"| TSM action classifier | {action['clip_count']} | macro-F1 | {action['metrics']['macro_f1']:.4f} |",
    ]
    trained_fisheye = report.get("fisheye_detector_on_fisheye")
    if trained_fisheye is not None:
        rows.append(
            f"| Fisheye-trained detector on fisheye | {trained_fisheye['image_count']} | "
            f"bbox mAP 50:95 | {trained_fisheye['metrics']['bbox_mAP_50_95']:.4f} |"
        )
    rows.extend(
        [
            "",
            "## Detector class metrics",
            "",
            "| Training/evaluation domain | Class | AP 50:95 | AP 50 | AR 50:95 max100 |",
            "|---|---|---:|---:|---:|",
        ]
    )
    detector_sections = [
        ("perspective → perspective", perspective),
        ("perspective → fisheye", fisheye),
    ]
    if trained_fisheye is not None:
        detector_sections.append(("fisheye → fisheye", trained_fisheye))
    for domain, section in detector_sections:
        for label, values in section["per_class"].items():
            rows.append(
                f"| {domain} | {label} | {values['ap_50_95']:.4f} | "
                f"{values['ap_50']:.4f} | {values['ar_50_95_max100']:.4f} |"
            )
    rows.extend(
        [
            "",
            "## Action class metrics",
            "",
            "| Class | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for label, values in action["per_class"].items():
        rows.append(
            f"| {label} | {values['precision']:.4f} | {values['recall']:.4f} | "
            f"{values['f1']:.4f} | {values['support']} |"
        )
    rows.extend(
        [
            "",
            "Confusion-matrix rows are truth labels and columns are predicted labels in this order: "
            + ", ".join(f"`{label}`" for label in action["labels"])
            + ".",
            "",
            "```text",
            *[" ".join(str(value) for value in row) for row in action["confusion_matrix_truth_rows"]],
            "```",
            "",
            "## Interpretation",
            "",
            report["interpretation"]["fisheye_domain_gap"],
            "",
            report["interpretation"]["deployment_status"],
            "",
        ]
    )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    arguments = parser.parse_args()
    output_root = arguments.output_root.resolve()
    report = build_report(output_root)
    json_path = output_root / "evaluation_summary.json"
    markdown_path = output_root / "evaluation_summary.md"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(_markdown(report), encoding="utf-8")
    print(_relative(json_path))
    print(_relative(markdown_path))


if __name__ == "__main__":
    main()
