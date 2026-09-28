#!/usr/bin/env python3
"""Classify one RGB security image; emit probabilities for human review."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from security_rgb import CLASSES
from security_rgb.model import image_transform, load_model, probabilities, write_json


def interpret(probability: np.ndarray, metadata: dict, region: dict | None) -> dict:
    """Describe observed classes without treating a negative result as clearance."""
    probability = np.asarray(probability, dtype=np.float64)
    if probability.shape != (len(CLASSES),) or not np.isfinite(probability).all():
        raise ValueError("invalid classification probabilities")
    if (probability < 0).any() or not np.isclose(probability.sum(), 1.0):
        raise ValueError("classification probabilities must sum to one")
    index = int(probability.argmax())
    confidence = float(probability[index])
    uncertain = confidence < metadata["minimum_label_confidence"]
    gate = metadata["alert_gate"]
    useful_gate = gate["validation_aiming_recall"] > 0 and gate["threshold"] <= 1.0
    aiming_review = bool(useful_gate and probability[2] >= gate["threshold"])
    reasons = []
    if uncertain:
        reasons.append("low_classification_confidence")
    if index != 0:
        reasons.append("possible_" + CLASSES[index])
    if aiming_review:
        reasons.append("aiming_review_threshold_reached")
    if region is not None:
        if not region["person_found"]:
            reasons.append("person_not_detected_full_image_fallback")
        if region["person_count"] > 1:
            reasons.append("multiple_people_only_one_region_classified")
    if not useful_gate:
        reasons.append("no_useful_validation_alert_operating_point")
    return {
        "label": "uncertain" if uncertain else CLASSES[index],
        "top_class": CLASSES[index],
        "confidence": confidence,
        "probabilities": dict(zip(CLASSES, map(float, probability))),
        "normalized_entropy": float(-(probability * np.log(np.maximum(probability, 1e-12))).sum() / np.log(len(CLASSES))),
        "aiming_review_requested": aiming_review,
        "human_review_required": bool(reasons),
        "review_reasons": reasons,
        "aiming_review_threshold": gate["threshold"],
        "useful_validation_alert_operating_point": useful_gate,
        "scene_cleared": False,
    }


class SecurityRGBPredictor:
    """Load once for an image collection; single-image CLI uses the same path."""

    def __init__(self, checkpoint: Path, device_name: str):
        self.checkpoint = checkpoint
        self.device = torch.device(device_name)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; use --device cpu")
        self.model, self.metadata = load_model(checkpoint, self.device)
        kind = self.metadata.get("preprocessing", {}).get("kind", "full_image")
        if kind not in {"full_image", "largest_detected_person"}:
            raise ValueError(f"unsupported checkpoint preprocessing: {kind}")
        self.cropper = None
        if kind == "largest_detected_person":
            from security_rgb.regions import PersonRegion
            with redirect_stdout(sys.stderr):
                self.cropper = PersonRegion(ROOT, self.metadata["preprocessing"], device_name)
        self.transform = image_transform(self.metadata["image_size"])

    def __call__(self, image_path: Path) -> dict:
        pipeline_started = time.perf_counter()
        with Image.open(image_path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        source_size = image.size
        region = None
        if self.cropper is not None:
            with redirect_stdout(sys.stderr):
                crop, region = self.cropper(np.array(image))
            image = Image.fromarray(crop)
        inputs = self.transform(image).unsqueeze(0).to(self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        with torch.inference_mode(), torch.autocast(device_type=self.device.type, enabled=self.device.type == "cuda"):
            logits = self.model(inputs).float().cpu().numpy()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        duration = time.perf_counter() - started
        probability = probabilities(logits, self.metadata["calibration"]["temperature"])[0]
        return {
            "schema_version": 2,
            "image": str(image_path.resolve()),
            "checkpoint": str(self.checkpoint.resolve()),
            "device": str(self.device),
            "image_size": {"width": source_size[0], "height": source_size[1]},
            "person_region": region,
            "prediction_scope": "selected_person_region" if region and region["person_found"] else "full_image",
            **interpret(probability, self.metadata, region),
            "model_forward_ms": duration * 1000,
            "image_pipeline_ms": (time.perf_counter() - pipeline_started) * 1000,
            "interpretation": "Visible-image class probabilities; not intent, civilian/military identity, probability of violence, or a safety guarantee. Low-confidence images remain uncertain.",
        }


def predict(image_path: Path, checkpoint: Path, device_name: str) -> dict:
    started = time.perf_counter()
    result = SecurityRGBPredictor(checkpoint, device_name)(image_path)
    result["cold_start_total_ms"] = (time.perf_counter() - started) * 1000
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models/security_rgb/resnet18_regions_v1/model.pt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is not None:
        if args.output.resolve() == args.image.resolve() or args.output.resolve().is_relative_to(args.checkpoint.resolve().parent):
            parser.error("output must not overwrite input image or model artifacts")
    torch.set_num_threads(8)
    result = predict(args.image, args.checkpoint, args.device)
    if args.output is not None:
        write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
