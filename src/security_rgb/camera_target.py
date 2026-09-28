"""Validated event-level metrics for a future camera-target RGB classifier."""

from __future__ import annotations

from collections import defaultdict
import math

import numpy as np

CLASSES = ("ordinary", "firearm_carrying", "aim_elsewhere", "aim_at_camera")
CAMERA_TARGET_INDEX = CLASSES.index("aim_at_camera")


def wilson_95_interval(hits: int, support: int) -> list[float] | None:
    if support <= 0:
        return None
    z = 1.959963984540054
    p = hits / support
    denominator = 1 + z * z / support
    center = (p + z * z / (2 * support)) / denominator
    radius = z * math.sqrt((p * (1 - p) + z * z / (4 * support)) / support) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("invalid calibration temperature")
    values = np.asarray(logits, dtype=np.float64) / temperature
    if values.ndim != 2 or values.shape[1] != len(CLASSES) or not np.isfinite(values).all():
        raise ValueError("invalid camera-target logits")
    values -= values.max(axis=1, keepdims=True)
    exponent = np.exp(values)
    return exponent / exponent.sum(axis=1, keepdims=True)


def clip_mean_logits(logits: np.ndarray, rows: list[dict]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if len(logits) != len(rows):
        raise ValueError("logits and labeled images have different lengths")
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["clip_id"]].append(index)
    means, labels, names = [], [], []
    for name, indices in groups.items():
        truths = {row["label"] for row in (rows[index] for index in indices)}
        if len(truths) != 1:
            raise ValueError(f"mixed action labels inside clip {name}")
        means.append(np.asarray(logits)[indices].mean(axis=0))
        labels.append(CLASSES.index(next(iter(truths))))
        names.append(name)
    return np.asarray(means), np.asarray(labels), names


def choose_operating_point(probs: np.ndarray, labels: np.ndarray, maximum_fpr: float = 0.05) -> dict:
    if probs.ndim != 2 or probs.shape[1] != len(CLASSES) or len(probs) != len(labels):
        raise ValueError("invalid operating-point inputs")
    if not 0 <= maximum_fpr < 1:
        raise ValueError("invalid maximum false positive rate")
    if set(labels.tolist()) != set(range(len(CLASSES))):
        raise ValueError("all four true classes are required for threshold selection")
    scores = probs[:, CAMERA_TARGET_INDEX]
    candidates = np.unique(np.concatenate(([1.0], np.nextafter(scores, np.inf))))
    feasible = []
    for threshold in candidates:
        flagged = scores >= threshold
        negative_rates = {CLASSES[index]: float(flagged[labels == index].mean())
                          for index in range(CAMERA_TARGET_INDEX)}
        if all(rate <= maximum_fpr for rate in negative_rates.values()):
            recall = float(flagged[labels == CAMERA_TARGET_INDEX].mean())
            feasible.append((recall, -float(threshold), negative_rates))
    if not feasible:
        raise ValueError("no feasible validation threshold")
    recall, negated_threshold, rates = max(feasible, key=lambda item: (item[0], item[1]))
    return {"threshold": -negated_threshold, "maximum_validation_fpr_each_negative_class": maximum_fpr,
            "validation_camera_aim_recall": recall, "validation_negative_false_positive_rates": rates,
            "purpose": "human_review_only", "selection_split": "validation_clips"}


def evaluate(probs: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    if probs.ndim != 2 or probs.shape[1] != len(CLASSES) or len(probs) != len(labels):
        raise ValueError("invalid evaluation inputs")
    if len(labels) == 0 or not np.isfinite(probs).all():
        raise ValueError("missing or invalid probabilities")
    predicted = probs.argmax(axis=1)
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    np.add.at(confusion, (labels, predicted), 1)
    per_class = {}
    for index, name in enumerate(CLASSES):
        correct = int(confusion[index, index])
        support = int(confusion[index].sum())
        called = int(confusion[:, index].sum())
        precision = correct / called if called else 0.0
        recall = correct / support if support else None
        f1 = 2 * precision * recall / (precision + recall) if recall is not None and precision + recall else 0.0
        per_class[name] = {"support": support, "precision": precision, "recall": recall,
                           "recall_wilson_95_interval": wilson_95_interval(correct, support), "f1": f1}
    review = probs[:, CAMERA_TARGET_INDEX] >= threshold
    flags = {name: {"support": int((labels == index).sum()),
                    "count": int(review[labels == index].sum()),
                    "rate": float(review[labels == index].mean()) if (labels == index).any() else None,
                    "wilson_95_interval": wilson_95_interval(
                        int(review[labels == index].sum()), int((labels == index).sum()))}
             for index, name in enumerate(CLASSES)}
    correct_total = int(np.sum(predicted == labels))
    return {"count": len(labels), "accuracy": float(np.mean(predicted == labels)),
            "accuracy_wilson_95_interval": wilson_95_interval(correct_total, len(labels)),
            "macro_f1": float(np.mean([item["f1"] for item in per_class.values()])),
            "per_class": per_class, "confusion_truth_rows": confusion.tolist(),
            "camera_aim_review_by_truth": flags}


def goal_gate(metrics: dict, *, required_success_rate: float = 0.98,
              maximum_false_positive_rate: float = 0.05,
              minimum_events_per_class: int = 100) -> dict:
    """Observed event-level gate; never a guarantee for untested deployment scenes."""
    if not 0 < required_success_rate <= 1 or not 0 <= maximum_false_positive_rate < 1:
        raise ValueError("invalid goal rate")
    if minimum_events_per_class < 1:
        raise ValueError("minimum test events must be positive")
    per_class = metrics["per_class"]
    review = metrics["camera_aim_review_by_truth"]
    support = {name: int(per_class[name]["support"]) for name in CLASSES}
    camera_recall = per_class["aim_at_camera"]["recall"]
    review_recall = review["aim_at_camera"]["rate"]
    negative_rates = {name: review[name]["rate"] for name in CLASSES[:-1]}
    requirements = {
        "minimum_events_each_class": all(count >= minimum_events_per_class for count in support.values()),
        "four_class_accuracy": metrics["accuracy"] >= required_success_rate,
        "camera_aim_class_recall": camera_recall is not None and camera_recall >= required_success_rate,
        "camera_aim_review_recall": review_recall is not None and review_recall >= required_success_rate,
        "negative_review_false_alarm_each_class": all(
            rate is not None and rate <= maximum_false_positive_rate for rate in negative_rates.values()),
    }
    return {"passed": all(requirements.values()), "requirements_met": requirements,
            "required_success_rate": required_success_rate,
            "maximum_false_positive_rate_each_negative_class": maximum_false_positive_rate,
            "minimum_events_per_class": minimum_events_per_class,
            "observed": {"four_class_accuracy": metrics["accuracy"],
                         "camera_aim_class_recall": camera_recall,
                         "camera_aim_review_recall": review_recall,
                         "negative_review_false_alarm_rates": negative_rates,
                         "events_per_class": support},
            "scope": "held-out labeled events only; no field reliability guarantee"}


def viewpoint_goal_gate(metrics: dict, data_audit: dict, **goal_kwargs) -> dict:
    decision = goal_gate(metrics, **goal_kwargs)
    viewpoint = data_audit["viewpoint_type"]
    if viewpoint == "underbody_fisheye":
        decision["requirements_met"]["flight_capture_test_only"] = (
            data_audit["capture_modes_by_split"]["test"] == ["flight"]
        )
    elif viewpoint != "fixed_rgb":
        raise ValueError("unsupported camera-target viewpoint")
    decision["passed"] = all(decision["requirements_met"].values())
    decision["viewpoint_type"] = viewpoint
    return decision


def object_type_goal_gate(probs: np.ndarray, labels: np.ndarray, clip_ids: list[str],
                          rows: list[dict], threshold: float, required_types: list[str] | tuple[str, ...],
                          *, required_success_rate: float = 0.98,
                          minimum_events_per_type: int = 100,
                          maximum_false_positive_rate: float = 0.05) -> dict:
    """Require recall and non-target false-alarm coverage for each prop type.

    This is a held-out event audit, not a substitute for real fisheye labels.
    An empty required type list cannot certify the UAV objective.
    """
    if (not 0 < required_success_rate <= 1 or minimum_events_per_type < 1
            or not 0 <= maximum_false_positive_rate < 1):
        raise ValueError("invalid object-type goal")
    if probs.ndim != 2 or probs.shape[1] != len(CLASSES) or len(probs) != len(labels) or len(probs) != len(clip_ids):
        raise ValueError("event predictions and identifiers have different lengths")
    if any(not isinstance(kind, str) or not kind for kind in required_types):
        raise ValueError("required object types must be nonempty strings")
    by_clip = defaultdict(set)
    for row in rows:
        by_clip[row["clip_id"]].add(row.get("object_type"))
    if set(by_clip) != set(clip_ids) or any(len(values) != 1 for values in by_clip.values()):
        raise ValueError("missing or inconsistent object_type within event")
    kinds = [next(iter(by_clip[clip_id])) for clip_id in clip_ids]
    if any(labels[index] != 0 and not isinstance(kind, str)
           for index, kind in enumerate(kinds)):
        raise ValueError("target-related event lacks object_type")
    declared = sorted(set(required_types))
    observed = sorted({kinds[index] for index in range(len(labels))
                       if labels[index] != 0})
    checked = sorted(set(declared) | set(observed))
    predicted = probs.argmax(axis=1)
    review = probs[:, CAMERA_TARGET_INDEX] >= threshold
    reports = {}
    for kind in checked:
        selected_by_class = {
            name: np.asarray([index for index, value in enumerate(kinds)
                              if value == kind and labels[index] == class_index], dtype=int)
            for class_index, name in enumerate(CLASSES) if class_index != 0
        }
        positive = selected_by_class["aim_at_camera"]
        support = len(positive)
        class_hits = int((predicted[positive] == CAMERA_TARGET_INDEX).sum())
        review_hits = int(review[positive].sum())
        class_recall = class_hits / support if support else None
        review_recall = review_hits / support if support else None
        negative_fpr = {
            name: float(review[selected].mean()) if len(selected) else None
            for name, selected in selected_by_class.items() if name != "aim_at_camera"
        }
        support_by_class = {name: len(selected) for name, selected in selected_by_class.items()}
        reports[kind] = {
            "support": support,
            "support_by_class": support_by_class,
            "class_recall": class_recall,
            "class_recall_wilson_95_interval": wilson_95_interval(class_hits, support),
            "review_recall": review_recall,
            "review_recall_wilson_95_interval": wilson_95_interval(review_hits, support),
            "negative_review_false_alarm_rates": negative_fpr,
            "passed": all(count >= minimum_events_per_type for count in support_by_class.values())
                      and class_recall >= required_success_rate
                      and review_recall >= required_success_rate
                      and all(rate <= maximum_false_positive_rate for rate in negative_fpr.values()),
        }
    return {
        "passed": bool(declared) and bool(observed) and all(item["passed"] for item in reports.values()),
        "required_types_declared": bool(declared),
        "declared_types": declared,
        "observed_types": observed,
        "required_success_rate": required_success_rate,
        "minimum_events_per_type": minimum_events_per_type,
        "maximum_false_positive_rate_each_negative_class": maximum_false_positive_rate,
        "by_object_type": reports,
        "scope": "held-out camera-aim events only; no field reliability guarantee",
    }


def subgroup_metrics(probs: np.ndarray, labels: np.ndarray, clip_ids: list[str],
                     rows: list[dict], field: str, threshold: float) -> dict:
    """Show held-out event errors by subject or camera setup without retuning the gate."""
    if len(probs) != len(labels) or len(probs) != len(clip_ids):
        raise ValueError("event predictions and identifiers have different lengths")
    values = defaultdict(set)
    for row in rows:
        values[row["clip_id"]].add(row[field])
    if any(len(items) != 1 for items in values.values()):
        raise ValueError(f"inconsistent {field} within event")
    if set(values) != set(clip_ids):
        raise ValueError("event identifiers do not match annotation rows")
    grouped = defaultdict(list)
    for index, clip_id in enumerate(clip_ids):
        grouped[next(iter(values[clip_id]))].append(index)
    reports = {}
    for value, indices in sorted(grouped.items()):
        report = evaluate(probs[indices], labels[indices], threshold)
        reports[str(value)] = {
            "event_count": report["count"], "accuracy": report["accuracy"],
            "accuracy_wilson_95_interval": report["accuracy_wilson_95_interval"],
            "camera_aim_class_recall": report["per_class"]["aim_at_camera"]["recall"],
            "camera_aim_review_by_truth": report["camera_aim_review_by_truth"],
            "confusion_truth_rows": report["confusion_truth_rows"],
        }
    return reports


def fit_temperature(clip_logits: np.ndarray, clip_labels: np.ndarray) -> dict:
    grid = np.geomspace(0.25, 8.0, 151)
    losses = [-np.log(np.maximum(softmax(clip_logits, float(t))[
        np.arange(len(clip_labels)), clip_labels], 1e-12)).mean() for t in grid]
    winner = int(np.argmin(losses))
    return {"temperature": float(grid[winner]), "validation_clip_nll": float(losses[winner]),
            "method": "validation_clips_only_grid_search"}
