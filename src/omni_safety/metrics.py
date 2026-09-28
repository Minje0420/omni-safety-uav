from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class ClassMetrics:
    precision: float
    recall: float
    f1: float
    support: int


def classification_report(
    truth: Sequence[str], prediction: Sequence[str], labels: Sequence[str]
) -> dict[str, object]:
    if len(truth) != len(prediction):
        raise ValueError("truth and prediction lengths differ")
    per_class: dict[str, ClassMetrics] = {}
    for label in labels:
        true_positive = sum(t == label and p == label for t, p in zip(truth, prediction))
        false_positive = sum(t != label and p == label for t, p in zip(truth, prediction))
        false_negative = sum(t == label and p != label for t, p in zip(truth, prediction))
        support = sum(t == label for t in truth)
        precision = _safe_divide(true_positive, true_positive + false_positive)
        recall = _safe_divide(true_positive, true_positive + false_negative)
        f1 = _safe_divide(2.0 * precision * recall, precision + recall)
        per_class[label] = ClassMetrics(precision, recall, f1, support)
    macro_f1 = _safe_divide(sum(value.f1 for value in per_class.values()), len(per_class))
    accuracy = _safe_divide(sum(t == p for t, p in zip(truth, prediction)), len(truth))
    return {"per_class": per_class, "macro_f1": macro_f1, "accuracy": accuracy}


def confusion_matrix(
    truth: Sequence[str], prediction: Sequence[str], labels: Sequence[str]
) -> tuple[tuple[int, ...], ...]:
    if len(truth) != len(prediction):
        raise ValueError("truth and prediction lengths differ")
    if len(labels) != len(set(labels)):
        raise ValueError("labels must be unique")
    index = {label: offset for offset, label in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    for expected, actual in zip(truth, prediction):
        if expected not in index or actual not in index:
            raise ValueError("truth and prediction must use declared labels")
        matrix[index[expected]][index[actual]] += 1
    return tuple(tuple(row) for row in matrix)


def expected_calibration_error(
    confidences: Sequence[float], correct: Sequence[bool], bins: int = 10
) -> float:
    if len(confidences) != len(correct):
        raise ValueError("confidence and correctness lengths differ")
    if bins <= 0:
        raise ValueError("bins must be positive")
    if any(value < 0.0 or value > 1.0 for value in confidences):
        raise ValueError("confidences must be in [0, 1]")
    if not confidences:
        return 0.0
    error = 0.0
    for index in range(bins):
        lower = index / bins
        upper = (index + 1) / bins
        members = [
            item
            for item, confidence in enumerate(confidences)
            if lower <= confidence < upper or (index == bins - 1 and confidence == 1.0)
        ]
        if not members:
            continue
        mean_confidence = sum(confidences[item] for item in members) / len(members)
        accuracy = sum(correct[item] for item in members) / len(members)
        error += len(members) / len(confidences) * abs(accuracy - mean_confidence)
    return error


def brier_score(probabilities: Sequence[float], targets: Sequence[bool]) -> float:
    if len(probabilities) != len(targets):
        raise ValueError("probability and target lengths differ")
    if not probabilities:
        return 0.0
    if any(value < 0.0 or value > 1.0 for value in probabilities):
        raise ValueError("probabilities must be in [0, 1]")
    return sum((probability - float(target)) ** 2 for probability, target in zip(probabilities, targets)) / len(probabilities)


def multiclass_brier_score(
    probabilities: Sequence[Sequence[float]],
    truth_indices: Sequence[int],
) -> float:
    if len(probabilities) != len(truth_indices):
        raise ValueError("probability and truth lengths differ")
    if not probabilities:
        return 0.0
    width = len(probabilities[0])
    if width < 2 or any(len(row) != width for row in probabilities):
        raise ValueError("probability rows must have one consistent width")
    total = 0.0
    for row, truth_index in zip(probabilities, truth_indices):
        if truth_index < 0 or truth_index >= width:
            raise ValueError("truth index is outside the probability row")
        if any(value < 0.0 or value > 1.0 for value in row):
            raise ValueError("probabilities must be in [0, 1]")
        if abs(sum(row) - 1.0) > 1e-4:
            raise ValueError("multiclass probability row must sum to one")
        total += sum(
            (value - float(index == truth_index)) ** 2
            for index, value in enumerate(row)
        )
    return total / len(probabilities)


def binary_roc_auc(probabilities: Sequence[float], targets: Sequence[bool]) -> float | None:
    """Return tie-aware ROC-AUC, or None when only one target class exists."""

    if len(probabilities) != len(targets):
        raise ValueError("probability and target lengths differ")
    if any(value < 0.0 or value > 1.0 for value in probabilities):
        raise ValueError("probabilities must be in [0, 1]")
    positives = sum(targets)
    negatives = len(targets) - positives
    if positives == 0 or negatives == 0:
        return None
    ordered = sorted(enumerate(probabilities), key=lambda item: item[1])
    ranks = [0.0] * len(ordered)
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and ordered[end][1] == ordered[start][1]:
            end += 1
        average_rank = ((start + 1) + end) / 2.0
        for offset in range(start, end):
            ranks[ordered[offset][0]] = average_rank
        start = end
    positive_rank_sum = sum(rank for rank, target in zip(ranks, targets) if target)
    return (positive_rank_sum - positives * (positives + 1) / 2.0) / (
        positives * negatives
    )


def angular_error_degrees(
    predicted_vectors: Iterable[tuple[float, float, float]],
    target_vectors: Iterable[tuple[float, float, float]],
) -> tuple[float, ...]:
    from math import acos, pi

    predicted = tuple(predicted_vectors)
    targets = tuple(target_vectors)
    if len(predicted) != len(targets):
        raise ValueError("predicted and target vector lengths differ")
    errors = []
    for first, second in zip(predicted, targets):
        first_norm = sqrt(sum(value * value for value in first))
        second_norm = sqrt(sum(value * value for value in second))
        if first_norm <= 1e-12 or second_norm <= 1e-12:
            raise ValueError("angular error requires non-zero vectors")
        cosine = sum(a * b for a, b in zip(first, second)) / (first_norm * second_norm)
        errors.append(acos(max(-1.0, min(1.0, cosine))) * 180.0 / pi)
    return tuple(errors)


def latency_percentiles(values_ms: Sequence[float]) -> Mapping[str, float]:
    if not values_ms:
        return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0}
    ordered = sorted(values_ms)
    return {
        "count": len(ordered),
        "p50_ms": _percentile(ordered, 0.50),
        "p95_ms": _percentile(ordered, 0.95),
        "p99_ms": _percentile(ordered, 0.99),
        "max_ms": ordered[-1],
    }


def _percentile(ordered: Sequence[float], quantile: float) -> float:
    if len(ordered) == 1:
        return ordered[0]
    position = quantile * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0
