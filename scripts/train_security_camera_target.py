#!/usr/bin/env python3
"""Train only on independently verified RGB camera-target labels."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from security_rgb.camera_target import (
    CLASSES, choose_operating_point, clip_mean_logits, evaluate,
    fit_temperature, object_type_goal_gate, softmax, subgroup_metrics, viewpoint_goal_gate,
)
from security_rgb.model import checkpoint_digest, image_transform, load_model, save_checkpoint, write_json
from train_security_direction_proxy import infer
from validate_camera_aim_manifest import SPLITS, valid_object_type, validate_rows


class CameraImages(Dataset):
    def __init__(self, rows: list[dict], size: int, training: bool):
        self.rows = rows
        self.transform = image_transform(size, training=training)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image_path = (ROOT / row["path"]).resolve()
        if not image_path.is_relative_to(ROOT / "data"):
            raise ValueError("input image outside project data")
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        return self.transform(image), CLASSES.index(row["label"]), index


def make_model(base: Path, device: torch.device):
    previous, metadata = load_model(base, torch.device("cpu"))
    old_state = previous.state_dict()
    old_state.pop("fc.weight")
    old_state.pop("fc.bias")
    model = models.resnet18(weights=None)
    missing, unexpected = model.load_state_dict(old_state, strict=False)
    if missing != ["fc.weight", "fc.bias"] or unexpected:
        raise ValueError("unexpected pretrained feature state")
    model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
    return model.to(device), metadata


def train(args):
    torch.set_num_threads(8)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    output = args.output_dir.resolve()
    if not output.is_relative_to(ROOT / "models/security_rgb"):
        raise ValueError("output must stay inside models/security_rgb")
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError("model output exists; choose another directory or --resume")
    payload = json.loads(args.manifest.read_text())
    if payload.get("schema_version") != 1 or payload.get("task") != "camera_target_rgb_classification":
        raise ValueError("camera-target manifest schema differs")
    audit = validate_rows(payload["items"], verify_images=True)
    viewpoint = audit["viewpoint_type"]
    if payload.get("viewpoint_type", viewpoint) != viewpoint:
        raise ValueError("manifest viewpoint disagrees with reviewed frames")
    splits = {name: [row for row in payload["items"] if row["split"] == name] for name in SPLITS}
    manifest_sha = checkpoint_digest(args.manifest)["sha256"]
    base = args.base_model.resolve()
    model, base_metadata = make_model(base, device)
    if base_metadata["image_size"] < 64:
        raise ValueError("invalid pretrained base")
    output.mkdir(parents=True, exist_ok=True)
    run = {"task": "camera_target_rgb_classification", "architecture": "torchvision.resnet18",
           "classes": list(CLASSES), "image_size": args.image_size, "input": "RGB full image",
           "viewpoint_type": viewpoint,
           "manifest": str(args.manifest.relative_to(ROOT)), "manifest_sha256": manifest_sha,
           "data_audit": audit, "base_checkpoint": str(base.relative_to(ROOT)),
           "base_checkpoint_sha256": checkpoint_digest(base)["sha256"],
           "physical_gpu_visible": os.environ.get("CUDA_VISIBLE_DEVICES", "unset"),
           "epochs": args.epochs, "seed": args.seed,
           "micro_batch_size": args.micro_batch_size,
           "effective_batch_size": args.micro_batch_size,
           "gradient_accumulation_steps": 1,
           "selection_rule": "validation clip 0.5*macro-F1 + 0.5*aim_at_camera F1; test not used",
           "threshold_rule": "validation clip max camera recall with each negative-class FPR <= target",
           "required_test_success_rate": args.required_success_rate,
           "minimum_test_events_per_class": args.minimum_test_events_per_class,
           "required_target_object_types": sorted(set(args.required_object_type)),
           "maximum_false_positive_rate": args.maximum_false_positive_rate}
    write_json(output / "run.json", run)
    counts = Counter(row["label"] for row in splits["train"])
    weights = [1.0 / counts[row["label"]] for row in splits["train"]]
    sampler_generator = torch.Generator().manual_seed(args.seed)
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True, generator=sampler_generator)
    loaders = {name: DataLoader(CameraImages(rows, args.image_size, name == "train"),
                                batch_size=args.micro_batch_size, sampler=sampler if name == "train" else None,
                                num_workers=args.num_workers, pin_memory=device.type == "cuda",
                                persistent_workers=args.num_workers > 0)
               for name, rows in splits.items()}
    optimizer = torch.optim.AdamW([
        {"params": model.fc.parameters(), "lr": args.learning_rate * 5},
        {"params": [parameter for name, parameter in model.named_parameters() if not name.startswith("fc.")],
         "lr": args.learning_rate},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    first_epoch, best_score, best_epoch, history = 1, -1.0, 0, []
    if args.resume:
        old = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
        if (old["manifest_sha256"], old["base_checkpoint_sha256"], old["epochs"], old["image_size"],
                old.get("micro_batch_size")) != (
                manifest_sha, run["base_checkpoint_sha256"], args.epochs, args.image_size,
                args.micro_batch_size):
            raise ValueError("resume data or schedule changed")
        model.load_state_dict(old["model_state"])
        optimizer.load_state_dict(old["optimizer"])
        scheduler.load_state_dict(old["scheduler"])
        scaler.load_state_dict(old["scaler"])
        sampler_generator.set_state(old["sampler_state"])
        first_epoch, best_score, best_epoch, history = old["epoch"] + 1, old["best_score"], old["best_epoch"], old["history"]
    started = time.monotonic()
    for epoch in range(first_epoch, args.epochs + 1):
        epoch_started = time.monotonic()
        model.train()
        total_loss, seen = 0.0, 0
        for images, labels, _ in loaders["train"]:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = torch.nn.functional.cross_entropy(model(images), labels, label_smoothing=0.04)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach()) * len(labels)
            seen += len(labels)
        scheduler.step()
        val_logits, _ = infer(model, loaders["validation"], device)
        val_clip_logits, val_labels, _ = clip_mean_logits(val_logits, splits["validation"])
        val_metrics = evaluate(softmax(val_clip_logits), val_labels, 1.0)
        score = 0.5 * val_metrics["macro_f1"] + 0.5 * val_metrics["per_class"]["aim_at_camera"]["f1"]
        if score > best_score:
            best_score, best_epoch = score, epoch
            save_checkpoint(output / "best_raw.pt", {**run, "epoch": epoch, "selection_score": score,
                            "model_state": {name: value.detach().cpu() for name, value in model.state_dict().items()},
                            "validation_uncalibrated_events": val_metrics})
        duration = time.monotonic() - epoch_started
        recent = [item["epoch_seconds"] for item in history[-4:]] + [duration]
        eta = float(np.mean(recent)) * (args.epochs - epoch) + max(15.0, float(np.mean(recent)))
        progress = {"status": "training", "pid": os.getpid(), "epoch": epoch, "epochs": args.epochs,
                    "train_loss": total_loss / seen, "validation_clip_macro_f1": val_metrics["macro_f1"],
                    "validation_clip_aim_at_camera_f1": val_metrics["per_class"]["aim_at_camera"]["f1"],
                    "best_epoch": best_epoch, "epoch_seconds": duration, "eta_seconds": eta,
                    "estimated_finish_utc": (datetime.now(timezone.utc) + timedelta(seconds=eta)).isoformat(),
                    "peak_allocated_vram_mib": torch.cuda.max_memory_allocated(device) / 1048576
                    if device.type == "cuda" else 0}
        history.append(progress)
        save_checkpoint(output / "last.pt", {"model_state": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                        "sampler_state": sampler_generator.get_state(), "manifest_sha256": manifest_sha,
                        "base_checkpoint_sha256": run["base_checkpoint_sha256"], "epochs": args.epochs,
                        "image_size": args.image_size, "micro_batch_size": args.micro_batch_size,
                        "epoch": epoch, "best_score": best_score,
                        "best_epoch": best_epoch, "history": history})
        write_json(output / "progress.json", progress)
        print(json.dumps(progress), flush=True)
    best = torch.load(output / "best_raw.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(best["model_state"])
    val_logits, val_frame_labels = infer(model, loaders["validation"], device)
    val_clip_logits, val_clip_labels, val_clip_ids = clip_mean_logits(val_logits, splits["validation"])
    calibration = fit_temperature(val_clip_logits, val_clip_labels)
    threshold = choose_operating_point(softmax(val_clip_logits, calibration["temperature"]), val_clip_labels,
                                       args.maximum_false_positive_rate)
    checkpoint = output / "model.pt"
    save_checkpoint(checkpoint, {**run, "model_state": best["model_state"], "best_epoch": best_epoch,
                    "calibration": calibration, "review_gate": threshold})
    write_json(Path(str(checkpoint) + ".json"), checkpoint_digest(checkpoint))
    test_logits, test_labels = infer(model, loaders["test"], device)
    test_clip_logits, test_clip_labels, test_clip_ids = clip_mean_logits(test_logits, splits["test"])
    temperature, boundary = calibration["temperature"], threshold["threshold"]
    test_clip_probs = softmax(test_clip_logits, temperature)
    test_clips = evaluate(test_clip_probs, test_clip_labels, boundary)
    test_frames = evaluate(softmax(test_logits, temperature), test_labels, boundary)
    validation_clips = evaluate(softmax(val_clip_logits, temperature), val_clip_labels, boundary)
    for split, frame_logits, frame_labels, clip_logits, clip_labels, clip_ids in (
        ("validation", val_logits, val_frame_labels, val_clip_logits, val_clip_labels, val_clip_ids),
        ("test", test_logits, test_labels, test_clip_logits, test_clip_labels, test_clip_ids),
    ):
        np.savez_compressed(output / f"{split}_predictions.npz",
                            frame_logits=frame_logits,
                            frame_labels=frame_labels,
                            clip_logits=clip_logits,
                            clip_labels=clip_labels)
        write_json(output / f"{split}_prediction_index.json", {
            "frame_paths": [row["path"] for row in splits[split]],
            "clip_ids": clip_ids,
        })
    observed_goal_gate = viewpoint_goal_gate(
        test_clips, audit, required_success_rate=args.required_success_rate,
        maximum_false_positive_rate=args.maximum_false_positive_rate,
        minimum_events_per_class=args.minimum_test_events_per_class,
    )
    object_type_gate = None
    if viewpoint == "underbody_fisheye":
        object_type_gate = object_type_goal_gate(
            test_clip_probs, test_clip_labels, test_clip_ids, splits["test"], boundary,
            args.required_object_type, required_success_rate=args.required_success_rate,
            minimum_events_per_type=args.minimum_test_events_per_class,
            maximum_false_positive_rate=args.maximum_false_positive_rate,
        )
        observed_goal_gate["requirements_met"]["object_type_coverage_and_error_rates"] = object_type_gate["passed"]
        observed_goal_gate["passed"] = all(observed_goal_gate["requirements_met"].values())
    metadata_by_clip = {row["clip_id"]: row for row in splits["test"]}
    test_error_cases = []
    for index, clip_id in enumerate(test_clip_ids):
        truth = CLASSES[int(test_clip_labels[index])]
        predicted = CLASSES[int(test_clip_probs[index].argmax())]
        review_requested = bool(test_clip_probs[index, -1] >= boundary)
        problems = []
        if truth != predicted:
            problems.append("wrong_four_class_prediction")
        if truth == "aim_at_camera" and not review_requested:
            problems.append("missed_camera_aim_review")
        if truth != "aim_at_camera" and review_requested:
            problems.append("false_camera_aim_review")
        if problems:
            row = metadata_by_clip[clip_id]
            test_error_cases.append({"clip_id": clip_id, "truth": truth, "predicted": predicted,
                                     "camera_aim_probability": float(test_clip_probs[index, -1]),
                                     "review_requested": review_requested, "problems": problems,
                                     "subject_id": row["subject_id"],
                                     "camera_setup_id": row["camera_setup_id"],
                                     "object_type": row.get("object_type")})
    write_json(output / "test_error_cases.json", {"cases": test_error_cases,
                                                      "count": len(test_error_cases)})
    negative_rates = test_clips["camera_aim_review_by_truth"]
    report = {**run, "status": "completed", "best_epoch": best_epoch,
              "calibration": calibration, "review_gate": threshold,
              "validation_clips": validation_clips, "test_clips": test_clips,
              "test_frames": test_frames, "test_goal_observed_gate": observed_goal_gate,
              "test_object_type_goal_gate": object_type_gate,
              "test_by_subject": subgroup_metrics(test_clip_probs, test_clip_labels, test_clip_ids,
                                                   splits["test"], "subject_id", boundary),
              "test_by_camera_setup": subgroup_metrics(test_clip_probs, test_clip_labels, test_clip_ids,
                                                        splits["test"], "camera_setup_id", boundary),
              "test_error_case_count": len(test_error_cases),
              "test_metric_scope": "held-out recorded events in manifest; not a field guarantee",
              "elapsed_seconds": time.monotonic() - started, "history": history}
    write_json(output / "metrics.json", report)
    write_json(output / "progress.json", {"status": "completed", "pid": os.getpid(),
                 "best_epoch": best_epoch, "elapsed_seconds": report["elapsed_seconds"]})
    print(json.dumps({"status": "completed", "checkpoint": str(checkpoint),
                      "test_goal_observed_gate_met": observed_goal_gate["passed"],
                      "test_clip_camera_aim_review": negative_rates,
                      "elapsed_seconds": report["elapsed_seconds"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/annotations/camera_target/manifest.json")
    parser.add_argument("--base-model", type=Path, default=ROOT / "models/security_rgb/resnet18_regions_v1/model.pt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models/security_rgb/camera_target_v1")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--micro-batch-size", "--batch-size", dest="micro_batch_size", type=int, default=32,
                        help="Physical samples per GPU forward/backward; --batch-size is a legacy alias")
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--maximum-false-positive-rate", type=float, default=0.05)
    parser.add_argument("--required-success-rate", type=float, default=0.98)
    parser.add_argument("--minimum-test-events-per-class", type=int, default=100)
    parser.add_argument("--required-object-type", action="append", default=[],
                        help="Reviewed camera-aim prop type required in independent UAV test; repeat per type")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.manifest = args.manifest.resolve()
    if args.epochs < 1 or args.micro_batch_size < 1 or args.image_size < 64 or args.num_workers < 0:
        parser.error("invalid training dimensions")
    if not 0 <= args.maximum_false_positive_rate < 1:
        parser.error("invalid false positive rate")
    if not 0 < args.required_success_rate <= 1 or args.minimum_test_events_per_class < 1:
        parser.error("invalid target success rate or test sample requirement")
    if any(not valid_object_type(kind) for kind in args.required_object_type):
        parser.error("--required-object-type must be a stable lowercase object type ID")
    train(args)


if __name__ == "__main__":
    main()
