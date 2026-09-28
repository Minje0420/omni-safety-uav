#!/usr/bin/env python3
"""Audit the trained RGB classifier against data, predictions, and real RGB inputs."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from prepare_security_rgb import sha256, validate_records
from predict_security_rgb import interpret
from security_rgb import CLASSES
from security_rgb.model import (
    checkpoint_digest, classification_metrics, detailed_report, fit_temperature,
    load_model, probabilities, select_alert_threshold, write_json,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(actual, expected, path="root"):
    """Validate nested numerical metrics without relying on rounded reports."""
    if isinstance(expected, dict):
        for key, value in expected.items():
            require(key in actual, f"missing {path}.{key}")
            compare(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        require(len(actual) == len(expected), f"list length differs: {path}")
        for index, (left, right) in enumerate(zip(actual, expected)):
            compare(left, right, f"{path}[{index}]")
    elif isinstance(expected, float):
        require(np.isclose(actual, expected, rtol=1e-9, atol=1e-10), f"metric differs: {path}")
    else:
        require(actual == expected, f"value differs: {path}")


def verify_image(row):
    path = (ROOT / row["path"]).resolve()
    require(path.is_relative_to(ROOT), "image path escaped project")
    require(sha256(path) == row["sha256"], f"image hash differs: {path}")


def audit(args):
    started = time.monotonic()
    directory = args.model_dir.resolve()
    report = json.loads((directory / "metrics.json").read_text())
    progress = json.loads((directory / "progress.json").read_text())
    require(report["status"] == progress["status"] == "completed", "training not completed")
    require(report["physical_gpu_visible"] == "0", "unexpected physical training GPU")
    require(len(report["history"]) == report["epochs"], "training schedule incomplete")
    _, metadata = load_model(directory / "model.pt", torch.device("cpu"))
    require(metadata["best_epoch"] == report["best_epoch"], "selected epoch differs")
    winner = max(report["history"], key=lambda item: item["selection_score"])
    require(winner["epoch"] == metadata["best_epoch"], "selection did not follow validation score")
    manifest_path = ROOT / report["manifest"]
    require(sha256(manifest_path) == metadata["manifest_sha256"] == report["manifest_sha256"], "manifest hash differs")
    manifest = json.loads(manifest_path.read_text())
    validation = validate_records(manifest["items"])
    compare(report["split_counts"], validation["split_counts"])
    checked_manifests = [manifest]
    preprocessing = metadata.get("preprocessing", {"kind": "full_image"})
    if preprocessing["kind"] == "largest_detected_person":
        parent_path = ROOT / "data/processed/security_rgb_v1/manifest.json"
        require(sha256(parent_path) == manifest["parent_manifest_sha256"], "parent manifest hash differs")
        parent = json.loads(parent_path.read_text())
        validate_records(parent["items"])
        parent_rows = {row["path"]: row for row in parent["items"]}
        for row in manifest["items"]:
            original = parent_rows[row["uncropped_path"]]
            for key in ("label", "split", "source", "group", "subject", "action_code"):
                require(row[key] == original[key], f"preprocessing changed {key}")
        detector_digest = checkpoint_digest(ROOT / preprocessing["checkpoint"])
        require(detector_digest["sha256"] == preprocessing["checkpoint_sha256"], "detector hash differs")
        checked_manifests.append(parent)
    count = 0
    for payload in checked_manifests:
        with ThreadPoolExecutor(max_workers=8) as executor:
            for _ in executor.map(verify_image, payload["items"]):
                count += 1
    ordinary_training = [row for row in manifest["items"] if row["split"] == "train" and row["label"] == "ordinary"]
    require(any(row["source"] == "firearm_actions_v2" for row in ordinary_training), "missing ordinary human actions")
    require(any(row["source"] == "sohas_everyday" for row in ordinary_training), "missing everyday object negatives")
    all_predictions = {}
    for split in ("validation", "test"):
        rows = [row for row in manifest["items"] if row["split"] == split]
        stored = np.load(directory / f"{split}_predictions.npz")
        saved_rows = json.loads((directory / f"{split}_predictions.json").read_text())["items"]
        require([row["path"] for row in rows] == [row["path"] for row in saved_rows], "prediction row order differs")
        labels = np.array([CLASSES.index(row["label"]) for row in rows])
        require(np.array_equal(labels, stored["labels"]), "prediction labels differ")
        probs = probabilities(stored["logits"], metadata["calibration"]["temperature"])
        require(np.allclose(probs, stored["probabilities"], rtol=1e-9, atol=1e-10), "saved probability differs")
        actual = detailed_report(probs, rows, metadata["alert_gate"]["threshold"])
        compare(actual, report[split])
        if split == "validation":
            compare(fit_temperature(stored["logits"], labels), metadata["calibration"])
            compare(select_alert_threshold(probs, labels, rows, metadata["alert_gate"]["target_maximum_false_positive_rate"]), metadata["alert_gate"])
        all_predictions[split] = (rows, probs)
    rows, test_probs = all_predictions["test"]
    actor_metrics = {}
    for subject in sorted({row["subject"] for row in rows if row["subject"] is not None}):
        selected = np.array([row["subject"] == subject for row in rows])
        labels = np.array([CLASSES.index(row["label"]) for row in rows])[selected]
        actor_metrics[subject] = classification_metrics(test_probs[selected], labels, metadata["alert_gate"]["threshold"])
    end_to_end_path = directory / "end_to_end_test.json"
    require(end_to_end_path.is_file(), "missing full original-RGB evaluation")
    end_to_end = json.loads(end_to_end_path.read_text())
    require(end_to_end["status"] == "completed", "original-RGB evaluation incomplete")
    require(end_to_end["checkpoint_digest"] == checkpoint_digest(directory / "model.pt"), "end-to-end model differs")
    require(end_to_end["manifest_sha256"] == report["manifest_sha256"], "end-to-end manifest differs")
    require(end_to_end["thresholds_refit"] is False, "test thresholds must remain fixed")
    require(len(end_to_end["items"]) == len(rows), "incomplete original-RGB evaluation")
    direct_probs = []
    for row, prediction in zip(rows, end_to_end["items"]):
        require(Path(prediction["image"]) == (ROOT / row.get("uncropped_path", row["path"])).resolve(), "original-RGB input mismatch")
        require(prediction["truth"] == row["label"], "original-RGB truth differs")
        scores = np.array([prediction["probabilities"][label] for label in CLASSES])
        compare(prediction, interpret(scores, metadata, prediction["person_region"]))
        direct_probs.append(scores)
    direct_metrics = detailed_report(np.array(direct_probs), rows, metadata["alert_gate"]["threshold"])
    compare(direct_metrics, end_to_end["test"])
    # Use fixed examples from all three classes. These are interface smoke checks,
    # not additional accuracy measurements or examples chosen for correct outputs.
    sample_paths = {
        "ordinary": "data/processed/security_rgb_v1/images/N10_C2_P3_V2_HB_2/000041.jpg",
        "firearm_carrying": "data/processed/security_rgb_v1/images/PCH1_C2_P3_V2_HB_2/000057.jpg",
        "aiming_like": "data/processed/security_rgb_v1/images/PAH1_C2_P3_V2_HB_2/000099.jpg",
    }
    smoke = {}
    for label, path in sample_paths.items():
        command = [sys.executable, str(ROOT / "scripts/predict_security_rgb.py"), "--image", str(ROOT / path),
                   "--checkpoint", str(directory / "model.pt"), "--device", args.device]
        result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=True)
        prediction = json.loads(result.stdout)
        require(prediction["label"] in (*CLASSES, "uncertain"), "undeclared output class")
        require(np.isclose(sum(prediction["probabilities"].values()), 1.0), "invalid output probabilities")
        require(prediction["scene_cleared"] is False, "prediction incorrectly clears scene")
        if metadata.get("preprocessing", {}).get("kind") == "largest_detected_person":
            require(prediction["person_region"] is not None, "person preprocessing did not run")
        smoke[label] = {"truth": label, "prediction": prediction}
    versions = {}
    for name in ("torch", "torchvision", "numpy", "pillow", "mmengine", "mmcv", "mmdet", "opencv-contrib-python-headless"):
        versions[name] = importlib.metadata.version(name)
    result = {
        "status": "passed", "scope": "trained RGB research classifier artifacts and CLI; not field deployment certification",
        "checkpoint": str((directory / "model.pt").relative_to(ROOT)),
        "checkpoint_digest": checkpoint_digest(directory / "model.pt"),
        "verified_image_files": count, "leakage_checks": validation,
        "training_ordinary_images": len(ordinary_training),
        "training_ordinary_sources": dict(Counter(row["source"] for row in ordinary_training)),
        "training_ordinary_actions_and_objects": dict(Counter(row["action_code"] for row in ordinary_training)),
        "calibration_recomputed_validation_only": True, "saved_metrics_recomputed": True,
        "original_RGB_pipeline_metrics_recomputed": True,
        "original_RGB_test_count": len(end_to_end["items"]),
        "original_RGB_test_accuracy": direct_metrics["frame_or_image"]["top1_accuracy"],
        "selected_by_validation_score": winner["epoch"], "test_by_subject": actor_metrics,
        "test_argmax_accuracy": report["test"]["frame_or_image"]["top1_accuracy"],
        "test_aiming_review_by_truth": report["test"]["frame_or_image"]["aiming_review_by_truth"],
        "smoke_inference": smoke, "python": sys.version, "package_versions": versions,
        "inference_physical_gpu_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "source_digests": {str(path.relative_to(ROOT)): checkpoint_digest(path) for path in
                           [ROOT / name for name in ("src/security_rgb/__init__.py", "src/security_rgb/model.py",
                                                    "src/security_rgb/regions.py", "scripts/predict_security_rgb.py",
                                                    "scripts/train_security_rgb.py", "scripts/prepare_security_rgb.py",
                                                    "scripts/prepare_security_rgb_regions.py", "scripts/evaluate_security_rgb.py",
                                                    "scripts/audit_security_rgb.py")]},
        "elapsed_seconds": time.monotonic() - started,
    }
    output = directory / "audit.json"
    write_json(output, result)
    print(json.dumps({"status": "passed", "audit": str(output), "image_files_verified": count,
                      "ordinary_training_images": len(ordinary_training),
                      "smoke_labels": {label: item["prediction"]["label"] for label, item in smoke.items()},
                      "elapsed_seconds": result["elapsed_seconds"]}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/security_rgb/resnet18_regions_v1")
    parser.add_argument("--device", default="cuda:0")
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
