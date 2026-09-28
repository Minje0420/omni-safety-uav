#!/usr/bin/env python3
"""Evaluate the actual RGB inference pipeline on every held-out original image."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

from predict_security_rgb import ROOT, SecurityRGBPredictor

import numpy as np
import torch

from security_rgb import CLASSES
from security_rgb.model import checkpoint_digest, detailed_report, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/security_rgb/resnet18_regions_v1")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(8)
    directory = args.model_dir.resolve()
    destination = directory / "end_to_end_test.json"
    if destination.exists():
        raise FileExistsError("end-to-end evaluation already exists; preserve the recorded result")
    predictor = SecurityRGBPredictor(directory / "model.pt", args.device)
    manifest_path = ROOT / predictor.metadata["manifest"]
    if checkpoint_digest(manifest_path)["sha256"] != predictor.metadata["manifest_sha256"]:
        raise ValueError("evaluation manifest changed")
    manifest = json.loads(manifest_path.read_text())
    rows = [row for row in manifest["items"] if row["split"] == "test"]
    predictions = []
    started = time.monotonic()
    for index, row in enumerate(rows, 1):
        source_path = ROOT / row.get("uncropped_path", row["path"])
        prediction = predictor(source_path)
        predictions.append({"truth": row["label"], "group": row["group"], "source": row["source"], **prediction})
        if index == 50:
            elapsed = time.monotonic() - started
            print(json.dumps({"status": "evaluating", "pid": os.getpid(), "processed": index, "total": len(rows),
                              "eta_seconds": elapsed / index * (len(rows) - index)}), flush=True)
    probability = np.array([[row["probabilities"][label] for label in CLASSES] for row in predictions])
    metrics = detailed_report(probability, rows, predictor.metadata["alert_gate"]["threshold"])
    measured = np.array([row["image_pipeline_ms"] for row in predictions[1:]])
    cached = json.loads((directory / "test_predictions.json").read_text())["items"]
    cached_probability = np.array([[row["probabilities"][label] for label in CLASSES] for row in cached])
    if [row["path"] for row in rows] != [row["path"] for row in cached]:
        raise ValueError("cached evaluation row order differs")
    review = {}
    for label in CLASSES:
        selected = [item for item in predictions if item["truth"] == label]
        review[label] = {"support": len(selected),
                         "human_review_required": sum(item["human_review_required"] for item in selected),
                         "uncertain": sum(item["label"] == "uncertain" for item in selected)}
    payload = {
        "status": "completed", "scope": "all test original RGB images through the same predictor as the CLI",
        "checkpoint": str((directory / "model.pt").relative_to(ROOT)),
        "checkpoint_digest": checkpoint_digest(directory / "model.pt"),
        "manifest_sha256": predictor.metadata["manifest_sha256"],
        "device": args.device, "physical_gpu_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "thresholds_refit": False, "test": metrics, "review_queue_by_truth": review,
        "original_vs_cached_crop_argmax_disagreements": int((probability.argmax(1) != cached_probability.argmax(1)).sum()),
        "elapsed_seconds": time.monotonic() - started,
        "per_image_pipeline_timing_ms": {"scope": "image read, detector, crop and classifier; model loaded once; first image excluded; shared GPU, not a latency guarantee",
                                         "p50": float(np.median(measured)), "p95": float(np.percentile(measured, 95))},
        "items": predictions,
    }
    write_json(destination, payload)
    print(json.dumps({"status": "completed", "path": str(destination), "test": metrics["frame_or_image"],
                      "review_queue_by_truth": review, "elapsed_seconds": payload["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
