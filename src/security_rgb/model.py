"""Image preprocessing, calibrated probabilities, and offline classification metrics."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import models, transforms

from . import CLASSES


class FitSquare:
    """Preserve aspect ratio and the entire subject; never center-crop away hands."""

    def __init__(self, size: int):
        self.size = size

    def __call__(self, image: Image.Image) -> Image.Image:
        return ImageOps.pad(image, (self.size, self.size), method=Image.Resampling.BILINEAR, color=(114, 114, 114))


class RandomDownsample:
    def __call__(self, image: Image.Image) -> Image.Image:
        if torch.rand(()).item() < 0.25:
            scale = float(torch.empty(()).uniform_(0.4, 0.9))
            reduced = (max(8, round(image.width * scale)), max(8, round(image.height * scale)))
            return image.resize(reduced, Image.Resampling.BILINEAR).resize(image.size, Image.Resampling.BILINEAR)
        return image


def image_transform(size: int, *, training: bool = False):
    stages = [FitSquare(size)]
    if training:
        stages += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(degrees=6, translate=(0.025, 0.025), scale=(0.93, 1.03), fill=114),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.12, hue=0.015),
            RandomDownsample(),
            transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.1),
        ]
    return transforms.Compose(stages + [transforms.ToTensor(), transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


class RGBImages(Dataset):
    def __init__(self, root: Path, rows: list[dict], size: int, *, training: bool = False):
        self.root = root
        self.rows = rows
        self.transform = image_transform(size, training=training)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = (self.root / row["path"]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("dataset path escaped project")
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        label = CLASSES.index(row["label"]) if row["label"] in CLASSES else -1
        return self.transform(image), label, index


def build_model(pretrained: Path | None = None):
    model = models.resnet18(weights=None)
    if pretrained is not None:
        model.load_state_dict(torch.load(pretrained, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
    return model


def probabilities(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    values = np.asarray(logits, dtype=np.float64) / temperature
    if values.ndim != 2 or values.shape[1] != len(CLASSES) or not np.isfinite(values).all():
        raise ValueError("invalid classification logits")
    values -= values.max(axis=1, keepdims=True)
    exponent = np.exp(values)
    return exponent / exponent.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> dict:
    candidates = np.geomspace(0.25, 8.0, 151)
    losses = [-np.log(np.maximum(probabilities(logits, float(t))[np.arange(len(labels)), labels], 1e-12)).mean() for t in candidates]
    index = int(np.argmin(losses))
    return {"temperature": float(candidates[index]), "validation_nll": float(losses[index]), "method": "validation_only_log_grid_NLL", "range": [0.25, 8.0]}


def select_alert_threshold(probability: np.ndarray, labels: np.ndarray, rows: list[dict], maximum_false_positive_rate: float = 0.01) -> dict:
    if not 0 <= maximum_false_positive_rate < 1:
        raise ValueError("false positive rate must lie in [0, 1)")
    scores = probability[:, 2]
    masks = {
        "ordinary": labels == 0,
        "carrying": labels == 1,
        "action_dataset_ordinary": (labels == 0) & np.array([row["source"] == "firearm_actions_v2" for row in rows]),
    }
    if any(not mask.any() for mask in masks.values()) or not (labels == 2).any():
        raise ValueError("all calibration subsets need examples")
    candidates = np.unique(np.concatenate(([0.0, 1.0], np.nextafter(scores, np.inf))))
    feasible = []
    for threshold in candidates:
        alert = scores >= threshold
        rates = {name: float(alert[mask].mean()) for name, mask in masks.items()}
        if all(rate <= maximum_false_positive_rate for rate in rates.values()):
            feasible.append((float(alert[labels == 2].mean()), -float(threshold), rates))
    if not feasible:
        raise ValueError("no feasible alert threshold")
    recall, negative_threshold, rates = max(feasible, key=lambda item: (item[0], item[1]))
    threshold = -negative_threshold
    return {
        "threshold": threshold, "target_maximum_false_positive_rate": maximum_false_positive_rate,
        "validation_aiming_recall": recall, "validation_false_positive_rates": rates,
        "method": "validation_only_maximum_recall_under_each_negative_subset_FPR_limit",
        "purpose": "human_review_queue_only", "alert_enabled": threshold <= 1.0,
        "validation_support": {name: int(mask.sum()) for name, mask in masks.items()},
    }


def classification_metrics(probability: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    predictions = probability.argmax(axis=1)
    confusion = np.zeros((3, 3), dtype=np.int64)
    np.add.at(confusion, (labels, predictions), 1)
    per_class = {}
    for index, label in enumerate(CLASSES):
        true = int(confusion[index, index])
        support = int(confusion[index].sum())
        predicted = int(confusion[:, index].sum())
        precision = true / predicted if predicted else 0.0
        recall = true / support if support else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0, "support": support}
    confidence = probability.max(axis=1)
    correct = predictions == labels
    ece = 0.0
    for index in range(10):
        selected = (confidence >= index / 10) & (confidence < (index + 1) / 10 if index < 9 else confidence <= 1)
        if selected.any():
            ece += float(selected.mean() * abs(confidence[selected].mean() - correct[selected].mean()))
    alert = probability[:, 2] >= threshold
    accepted = confidence >= 0.65
    accepted_counts = {}
    for index, label in enumerate(CLASSES):
        selected = labels == index
        accepted_counts[label] = {
            "support": int(selected.sum()),
            "classified": int((selected & accepted).sum()),
            "uncertain": int((selected & ~accepted).sum()),
            "misclassified": int((selected & accepted & ~correct).sum()),
        }
    alert_metrics = {}
    for index, label in enumerate(CLASSES):
        selected = labels == index
        support = int(selected.sum())
        alert_metrics[label] = {"count": int(alert[selected].sum()), "support": support, "rate": float(alert[selected].mean()) if support else None}
    return {
        "sample_count": int(len(labels)), "top1_accuracy": float(correct.mean()),
        "macro_f1": float(np.mean([item["f1"] for item in per_class.values()])),
        "per_class": per_class, "confusion_matrix_truth_rows": confusion.tolist(),
        "ece_10_bins": ece,
        "negative_log_likelihood": float(-np.log(np.maximum(probability[np.arange(len(labels)), labels], 1e-12)).mean()),
        "multiclass_brier_score": float(np.square(probability - np.eye(3)[labels]).sum(axis=1).mean()),
        "ordinary_argmax_as_aiming_count": int(confusion[0, 2]),
        "ordinary_argmax_as_armed_count": int(confusion[0, 1:].sum()),
        "aiming_review_threshold": threshold, "aiming_review_by_truth": alert_metrics,
        "confidence_filtered_output": {
            "minimum_confidence": 0.65, "classified": int(accepted.sum()),
            "uncertain": int((~accepted).sum()),
            "coverage": float(accepted.mean()),
            "accuracy_among_classified": float(correct[accepted].mean()) if accepted.any() else None,
            "ordinary_as_aiming": int(((labels == 0) & (predictions == 2) & accepted).sum()),
            "by_class": accepted_counts,
        },
    }


def detailed_report(probability: np.ndarray, rows: list[dict], threshold: float) -> dict:
    labels = np.array([CLASSES.index(row["label"]) for row in rows], dtype=np.int64)
    report = {"frame_or_image": classification_metrics(probability, labels, threshold), "by_source": {}}
    for source in sorted({row["source"] for row in rows}):
        selected = np.array([row["source"] == source for row in rows])
        report["by_source"][source] = classification_metrics(probability[selected], labels[selected], threshold)
    clip_groups = defaultdict(list)
    for index, row in enumerate(rows):
        if row["source"] == "firearm_actions_v2":
            clip_groups[row["group"]].append(index)
    clip_probability, clip_labels = [], []
    for indices in clip_groups.values():
        if len(set(labels[indices].tolist())) != 1:
            raise ValueError("inconsistent clip labels")
        clip_probability.append(probability[indices].mean(axis=0))
        clip_labels.append(labels[indices[0]])
    if clip_probability:
        report["action_clip_mean_probability"] = classification_metrics(np.array(clip_probability), np.array(clip_labels), threshold)
    return report


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_checkpoint(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def checkpoint_digest(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"sha256": digest.hexdigest(), "size_bytes": path.stat().st_size}


def load_model(checkpoint: Path, device: torch.device):
    sidecar = json.loads(Path(str(checkpoint) + ".json").read_text())
    if checkpoint_digest(checkpoint) != {key: sidecar[key] for key in ("sha256", "size_bytes")}:
        raise ValueError("checkpoint checksum mismatch")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload["classes"] != list(CLASSES) or payload["task"] != "single_RGB_security_image_classification":
        raise ValueError("checkpoint class order or task mismatch")
    model = build_model()
    model.load_state_dict(payload["model_state"])
    model.to(device).eval()
    return model, payload
