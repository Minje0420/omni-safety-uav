#!/usr/bin/env python3
"""Review a short RGB event with a genuinely trained camera-target checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from security_rgb.camera_target import CAMERA_TARGET_INDEX, CLASSES, softmax
from security_rgb.model import checkpoint_digest, image_transform, write_json


def interpret_clip(probabilities: np.ndarray, gate: dict) -> dict:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.shape != (len(CLASSES),) or not np.isfinite(probabilities).all():
        raise ValueError("invalid camera-target clip probabilities")
    if (probabilities < 0).any() or not np.isclose(probabilities.sum(), 1.0):
        raise ValueError("camera-target probabilities must sum to one")
    threshold = float(gate["threshold"])
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("invalid validation-selected review threshold")
    top_index = int(probabilities.argmax())
    review = bool(probabilities[CAMERA_TARGET_INDEX] >= threshold)
    return {
        "top_class": CLASSES[top_index],
        "confidence": float(probabilities[top_index]),
        "probabilities": dict(zip(CLASSES, map(float, probabilities))),
        "camera_aim_review_requested": review,
        "human_review_required": True,
        "review_threshold": threshold,
        "threshold_source": "validation_clips",
        "scene_cleared": False,
        "interpretation": "Observed event class for human review; not proof of intent or a field safety guarantee.",
    }


class CameraTargetPredictor:
    def __init__(self, checkpoint: Path, device_name: str):
        self.checkpoint = checkpoint.resolve()
        if not self.checkpoint.is_file():
            raise FileNotFoundError("camera-target checkpoint does not exist; verified training has not completed")
        sidecar = json.loads(Path(str(self.checkpoint) + ".json").read_text())
        if checkpoint_digest(self.checkpoint) != {key: sidecar[key] for key in ("sha256", "size_bytes")}:
            raise ValueError("camera-target checkpoint checksum mismatch")
        self.metadata = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        if self.metadata.get("task") != "camera_target_rgb_classification" or self.metadata.get("classes") != list(CLASSES):
            raise ValueError("not a verified camera-target classifier checkpoint")
        if self.metadata.get("input") != "RGB full image":
            raise ValueError("unsupported camera-target preprocessing")
        if self.metadata.get("viewpoint_type", "fixed_rgb") not in {"fixed_rgb", "underbody_fisheye"}:
            raise ValueError("unsupported camera-target viewpoint")
        self.device = torch.device(device_name)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        self.model = models.resnet18(weights=None)
        self.model.fc = torch.nn.Linear(self.model.fc.in_features, len(CLASSES))
        self.model.load_state_dict(self.metadata["model_state"])
        self.model.to(self.device).eval()
        self.transform = image_transform(self.metadata["image_size"])

    @torch.inference_mode()
    def __call__(self, frames: list[Path]) -> dict:
        if len(frames) < 2:
            raise ValueError("at least two frames from one event are required for a clip-level decision")
        inputs = []
        for frame in frames:
            with Image.open(frame) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            inputs.append(self.transform(image))
        started = time.perf_counter()
        logits = []
        for offset in range(0, len(inputs), 32):
            batch = torch.stack(inputs[offset:offset + 32]).to(self.device)
            with torch.autocast(device_type=self.device.type, enabled=self.device.type == "cuda"):
                logits.append(self.model(batch).float().cpu().numpy())
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        mean_logits = np.concatenate(logits).mean(axis=0, keepdims=True)
        temperature = self.metadata["calibration"]["temperature"]
        probabilities = softmax(mean_logits, temperature)[0]
        return {
            "schema_version": 1,
            "task": "camera_target_rgb_classification",
            "viewpoint_type": self.metadata.get("viewpoint_type", "fixed_rgb"),
            "checkpoint": str(self.checkpoint),
            "frames": [str(path.resolve()) for path in frames],
            "frame_count": len(frames),
            "device": str(self.device),
            "model_forward_ms": (time.perf_counter() - started) * 1000,
            **interpret_clip(probabilities, self.metadata["review_gate"]),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, nargs="+", required=True)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models/security_rgb/camera_target_v1/model.pt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is not None:
        if args.output.resolve() in {frame.resolve() for frame in args.frames} or args.output.resolve().is_relative_to(
                args.checkpoint.resolve().parent):
            parser.error("output must not overwrite an input image or model artifact")
    torch.set_num_threads(8)
    result = CameraTargetPredictor(args.checkpoint, args.device)(args.frames)
    if args.output is not None:
        write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
