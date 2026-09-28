from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from .dataset import DatasetItem, load_dataset_manifest


VERIFIER_CLASSES = ("lookalike", "firearm")


def parse_bbox_xywh(value: str) -> tuple[float, float, float, float]:
    fields = tuple(float(item) for item in value.split(","))
    if len(fields) != 4:
        raise ValueError("bbox_xywh must contain four comma-separated values")
    x, y, width, height = fields
    if x < 0.0 or y < 0.0 or width <= 0.0 or height <= 0.0:
        raise ValueError("bbox_xywh must be non-negative with positive dimensions")
    return fields


def crop_with_context(image, bbox: Sequence[float], context_fraction: float = 0.25):
    if not 0.0 <= context_fraction <= 2.0:
        raise ValueError("context fraction must be in [0, 2]")
    x, y, width, height = (float(value) for value in bbox)
    pad_x = width * context_fraction
    pad_y = height * context_fraction
    left = max(0, int(x - pad_x))
    top = max(0, int(y - pad_y))
    right = min(image.width, int(x + width + pad_x + 0.999))
    bottom = min(image.height, int(y + height + pad_y + 0.999))
    if right <= left or bottom <= top:
        raise ValueError("bounding box produces an empty crop")
    return image.crop((left, top, right, bottom))


class FirearmCropDataset:
    """Torch-compatible crop dataset with no torch import at module import time."""

    def __init__(
        self,
        items: Sequence[DatasetItem],
        transform: Callable,
        *,
        context_fraction: float = 0.25,
    ) -> None:
        self.items = tuple(items)
        self.transform = transform
        self.context_fraction = context_fraction

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        from PIL import Image

        item = self.items[index]
        if item.label not in VERIFIER_CLASSES:
            raise ValueError(f"unsupported verifier label: {item.label}")
        bbox = parse_bbox_xywh(item.attributes["bbox_xywh"])
        with Image.open(item.path) as source:
            image = source.convert("RGB")
            crop = crop_with_context(image, bbox, self.context_fraction)
        return self.transform(crop), VERIFIER_CLASSES.index(item.label)


def load_verifier_splits(
    project_root: str | Path,
    *,
    maximum_items_per_split: int | None = None,
) -> dict[str, tuple[DatasetItem, ...]]:
    root = Path(project_root).resolve()
    manifest = load_dataset_manifest(
        root / "data/annotations/firearm_verifier/manifest.json", root / "data"
    )
    if manifest.labels != frozenset(VERIFIER_CLASSES):
        raise ValueError("firearm verifier manifest has an unexpected class set")
    result = {}
    for split in ("train", "validation", "test"):
        selected = tuple(item for item in manifest.items if item.split == split)
        if maximum_items_per_split is not None:
            selected = selected[:maximum_items_per_split]
        if not selected:
            raise ValueError(f"firearm verifier split is empty: {split}")
        result[split] = selected
    return result


def build_resnet18_verifier(pretrained_path: str | Path | None = None):
    import torch
    from torchvision.models import resnet18

    model = resnet18(weights=None)
    if pretrained_path is not None:
        state = torch.load(Path(pretrained_path), map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    model.fc = torch.nn.Linear(model.fc.in_features, len(VERIFIER_CLASSES))
    return model


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_checkpoint_with_sidecar(path: str | Path, payload: dict) -> Path:
    import torch

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)
    digest = file_sha256(destination)
    metadata = destination.with_suffix(destination.suffix + ".json")
    metadata.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "architecture": payload["architecture"],
                "classes": payload["classes"],
                "size_bytes": destination.stat().st_size,
                "sha256": digest,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return metadata


@dataclass(frozen=True)
class BinaryMetrics:
    threshold: float
    accuracy: float
    precision: float
    recall: float
    specificity: float
    f1: float
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int


def binary_metrics(
    probabilities: Sequence[float], labels: Sequence[int], threshold: float
) -> BinaryMetrics:
    if len(probabilities) != len(labels) or not probabilities:
        raise ValueError("probabilities and labels must be non-empty and equally sized")
    predicted = [value >= threshold for value in probabilities]
    truth = [bool(value) for value in labels]
    tp = sum(item and actual for item, actual in zip(predicted, truth))
    fp = sum(item and not actual for item, actual in zip(predicted, truth))
    tn = sum(not item and not actual for item, actual in zip(predicted, truth))
    fn = sum(not item and actual for item, actual in zip(predicted, truth))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return BinaryMetrics(
        threshold=threshold,
        accuracy=(tp + tn) / len(truth),
        precision=precision,
        recall=recall,
        specificity=specificity,
        f1=f1,
        true_positive=tp,
        false_positive=fp,
        true_negative=tn,
        false_negative=fn,
    )


def calibrate_threshold(
    probabilities: Sequence[float],
    labels: Sequence[int],
    *,
    minimum_recall: float = 0.95,
) -> BinaryMetrics:
    if not 0.0 < minimum_recall <= 1.0:
        raise ValueError("minimum recall must be in (0, 1]")
    candidates = sorted({0.0, 1.0, *(float(value) for value in probabilities)})
    metrics = [binary_metrics(probabilities, labels, value) for value in candidates]
    feasible = [item for item in metrics if item.recall >= minimum_recall]
    if not feasible:
        return max(metrics, key=lambda item: (item.recall, item.specificity, item.threshold))
    return max(feasible, key=lambda item: (item.specificity, item.precision, item.threshold))


def verified_object_confidence(
    detector_probability: float,
    verifier_probability: float,
    verifier_threshold: float,
) -> float | None:
    for value in (detector_probability, verifier_probability, verifier_threshold):
        if not 0.0 <= value <= 1.0:
            raise ValueError("proposal probabilities and threshold must be in [0, 1]")
    if verifier_probability < verifier_threshold:
        return None
    return detector_probability * verifier_probability


class FirearmProposalVerifier:
    """Second-stage firearm/lookalike classifier for detector proposals."""

    def __init__(self, checkpoint: str | Path, device: str):
        import torch
        from torchvision.transforms import v2

        checkpoint = Path(checkpoint)
        metadata = json.loads(
            checkpoint.with_suffix(checkpoint.suffix + ".json").read_text(encoding="utf-8")
        )
        if checkpoint.stat().st_size != int(metadata["size_bytes"]):
            raise RuntimeError("firearm verifier checkpoint size mismatch")
        if file_sha256(checkpoint) != str(metadata["sha256"]):
            raise RuntimeError("firearm verifier checkpoint hash mismatch")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if tuple(payload["classes"]) != VERIFIER_CLASSES:
            raise RuntimeError("firearm verifier class order mismatch")
        self.model = build_resnet18_verifier()
        self.model.load_state_dict(payload["model_state"])
        self.model.to(device).eval()
        self.device = device
        self.threshold = float(payload["threshold"])
        self.transform = v2.Compose(
            [
                v2.Resize((224, 224), antialias=True),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(
                    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
                ),
            ]
        )

    def probabilities(self, rgb_crops: Sequence) -> tuple[float, ...]:
        import torch
        from PIL import Image

        if not rgb_crops:
            return ()
        tensors = []
        for crop in rgb_crops:
            image = Image.fromarray(crop) if not isinstance(crop, Image.Image) else crop
            tensors.append(self.transform(image.convert("RGB")))
        batch = torch.stack(tensors).to(self.device)
        with torch.inference_mode():
            values = self.model(batch).softmax(dim=1)[:, 1]
        return tuple(float(value) for value in values.cpu())
