#!/usr/bin/env python3
"""Train a standalone three-class security RGB model including everyday negatives."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from security_rgb import CLASSES
from security_rgb.model import (
    RGBImages, build_model, checkpoint_digest, detailed_report,
    fit_temperature, probabilities, save_checkpoint, select_alert_threshold, write_json,
)
from prepare_security_rgb import validate_records

ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def infer(model, loader, device):
    model.eval()
    logits, labels, indices = [], [], []
    for inputs, targets, sample_indices in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            outputs = model(inputs.to(device, non_blocking=True))
        logits.append(outputs.float().cpu().numpy())
        labels.append(targets.numpy())
        indices.append(sample_indices.numpy())
    order = np.argsort(np.concatenate(indices))
    return np.concatenate(logits)[order], np.concatenate(labels)[order]


def worker_seed(worker_id):
    worker_seed_value = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed_value)
    random.seed(worker_seed_value)


def train(args):
    torch.set_num_threads(8)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("high")
    output = args.output_dir.resolve()
    if not output.is_relative_to(ROOT / "models/security_rgb"):
        raise ValueError("output must stay inside models/security_rgb")
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError("output already exists; use --resume or a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text())
    validate_records(manifest["items"])
    manifest_digest = checkpoint_digest(args.manifest)
    splits = {name: [row for row in manifest["items"] if row["split"] == name] for name in ("train", "validation", "test", "challenge")}
    source_counts = Counter((row["label"], row["source"]) for row in splits["train"])
    sources_per_class = Counter(label for label, _ in source_counts)
    weights = [1.0 / (source_counts[(row["label"], row["source"])] * sources_per_class[row["label"]]) for row in splits["train"]]
    generator = torch.Generator().manual_seed(args.seed)
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True, generator=generator)
    loaders = {}
    for name, rows in splits.items():
        if not rows:
            continue
        loaders[name] = DataLoader(
            RGBImages(ROOT, rows, args.image_size, training=name == "train"),
            batch_size=args.batch_size, sampler=sampler if name == "train" else None,
            num_workers=args.num_workers, pin_memory=device.type == "cuda",
            persistent_workers=args.num_workers > 0, worker_init_fn=worker_seed,
        )
    model = build_model(ROOT / "models/pretrained/resnet18-f37072fd.pth").to(device)
    optimizer = torch.optim.AdamW([
        {"params": [parameter for name, parameter in model.named_parameters() if not name.startswith("fc.")], "lr": args.learning_rate},
        {"params": model.fc.parameters(), "lr": args.learning_rate * 5},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.04)
    start_epoch, best_score, best_epoch = 1, -float("inf"), 0
    history = []
    if args.resume:
        previous = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
        if previous["manifest_sha256"] != manifest_digest["sha256"] or previous["epochs"] != args.epochs or previous["image_size"] != args.image_size:
            raise ValueError("resume data or schedule differs")
        model.load_state_dict(previous["model_state"])
        optimizer.load_state_dict(previous["optimizer"])
        scheduler.load_state_dict(previous["scheduler"])
        scaler.load_state_dict(previous["scaler"])
        generator.set_state(previous["sampler_state"])
        start_epoch = previous["epoch"] + 1
        best_score, best_epoch, history = previous["best_score"], previous["best_epoch"], previous["history"]
    started = time.monotonic()
    run = {
        "pid": os.getpid(), "task": "single_RGB_security_image_classification",
        "architecture": "torchvision.resnet18", "classes": list(CLASSES),
        "image_size": args.image_size, "manifest": str(args.manifest.relative_to(ROOT)),
        "manifest_sha256": manifest_digest["sha256"], "epochs": args.epochs,
        "seed": args.seed, "split_counts": manifest["split_counts"],
        "sampler": "equal class mass; equal source mass within class",
        "physical_gpu_visible": os.environ.get("CUDA_VISIBLE_DEVICES", "not set"),
        "preprocessing": manifest.get("preprocessing", {"kind": "full_image"}),
    }
    write_json(output / "run.json", run)
    print(json.dumps({"event": "training_started", **run}), flush=True)
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = time.monotonic()
        model.train()
        total_loss, seen = 0.0, 0
        for images, labels, _ in loaders["train"]:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(images)
                loss = loss_fn(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach()) * len(labels)
            seen += len(labels)
        scheduler.step()
        validation_logits, validation_labels = infer(model, loaders["validation"], device)
        validation = detailed_report(probabilities(validation_logits), splits["validation"], 0.5)
        action_score = validation["by_source"]["firearm_actions_v2"]["macro_f1"]
        ordinary_count = validation["frame_or_image"]["per_class"]["ordinary"]["support"]
        false_aim_rate = validation["frame_or_image"]["ordinary_argmax_as_aiming_count"] / ordinary_count
        selection_score = action_score - 0.5 * false_aim_rate
        if selection_score > best_score:
            best_score, best_epoch = selection_score, epoch
            save_checkpoint(output / "best_raw.pt", {
                **run, "epoch": epoch, "model_state": {name: value.detach().cpu() for name, value in model.state_dict().items()},
                "selection_score": selection_score, "validation_uncalibrated": validation,
            })
        duration = time.monotonic() - epoch_started
        recent = [item["epoch_seconds"] for item in history[-4:]] + [duration]
        eta = float(np.mean(recent)) * (args.epochs - epoch) + max(15.0, float(np.mean(recent)))
        record = {
            "status": "training", "pid": os.getpid(), "epoch": epoch, "epochs": args.epochs,
            "train_loss": total_loss / seen, "selection_score": selection_score,
            "validation_action_macro_f1": action_score,
            "validation_ordinary_argmax_aiming_rate": false_aim_rate,
            "best_epoch": best_epoch, "epoch_seconds": duration, "eta_seconds": eta,
            "estimated_finish_utc": (datetime.now(timezone.utc) + timedelta(seconds=eta)).isoformat(),
            "peak_allocated_vram_mib": torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0,
        }
        history.append(record)
        save_checkpoint(output / "last.pt", {
            "model_state": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "sampler_state": generator.get_state(),
            "epoch": epoch, "epochs": args.epochs, "image_size": args.image_size,
            "manifest_sha256": manifest_digest["sha256"], "best_score": best_score,
            "best_epoch": best_epoch, "history": history,
        })
        write_json(output / "progress.json", record)
        print(json.dumps(record), flush=True)
    write_json(output / "progress.json", {"status": "calibrating_and_evaluating", "pid": os.getpid(), "best_epoch": best_epoch})
    best = torch.load(output / "best_raw.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(best["model_state"])
    val_logits, val_labels = infer(model, loaders["validation"], device)
    calibration = fit_temperature(val_logits, val_labels)
    val_probability = probabilities(val_logits, calibration["temperature"])
    gate = select_alert_threshold(val_probability, val_labels, splits["validation"], args.maximum_false_positive_rate)
    final = {
        **run, "model_state": best["model_state"], "best_epoch": best_epoch,
        "calibration": calibration, "alert_gate": gate, "minimum_label_confidence": 0.65,
        "input": "RGB full image or caller-provided region; full-image training uses one actor",
        "label_semantics": manifest["label_semantics"],
    }
    checkpoint = output / "model.pt"
    save_checkpoint(checkpoint, final)
    write_json(Path(str(checkpoint) + ".json"), {**checkpoint_digest(checkpoint), "classes": list(CLASSES), "architecture": run["architecture"], "best_epoch": best_epoch})
    test_logits, test_labels = infer(model, loaders["test"], device)
    test_probability = probabilities(test_logits, calibration["temperature"])
    for name, logits, labels, probs in (("validation", val_logits, val_labels, val_probability), ("test", test_logits, test_labels, test_probability)):
        np.savez_compressed(output / f"{name}_predictions.npz", logits=logits, labels=labels, probabilities=probs)
        write_json(output / f"{name}_predictions.json", {"items": [{"path": row["path"], "group": row["group"], "source": row["source"], "label": row["label"], "probabilities": dict(zip(CLASSES, map(float, probability)))} for row, probability in zip(splits[name], probs)]})
    report = {
        **run, "status": "completed", "best_epoch": best_epoch,
        "elapsed_this_run_seconds": time.monotonic() - started,
        "selection_rule": "validation action-dataset macro-F1 minus 0.5 * validation ordinary-as-aiming rate; test never used for selection",
        "calibration": calibration, "alert_gate": gate,
        "validation": detailed_report(val_probability, splits["validation"], gate["threshold"]),
        "test": detailed_report(test_probability, splits["test"], gate["threshold"]),
        "history": history,
        "limitations": [
            manifest["validation_limitation"], manifest["frame_label_limitation"],
            "Frame counts are correlated within videos; clip-mean metrics are reported separately.",
            "SOHAS groups are source-separated, not proven person-separated. Only four actors are available in the action source.",
            "No real fisheye, deployment-camera, or multi-person calibration; softmax cannot guarantee detection of out-of-distribution images.",
            "ordinary is an observed no-firearm training class, not civilian identity or a guarantee of safety.",
            "Firearm Actions data is CC BY-NC 3.0; commercial use requires the owner's permission.",
        ],
    }
    if "challenge" in loaders:
        challenge_logits, _ = infer(model, loaders["challenge"], device)
        challenge_probability = probabilities(challenge_logits, calibration["temperature"])
        write_json(output / "challenge_predictions.json", {"interpretation": "PAH9 reload: outside training label taxonomy, not safe-negative ground truth or person-disjoint evaluation", "items": [{"path": row["path"], "subject": row["subject"], "probabilities": dict(zip(CLASSES, map(float, probability)))} for row, probability in zip(splits["challenge"], challenge_probability)]})
    write_json(output / "metrics.json", report)
    write_json(output / "progress.json", {"status": "completed", "pid": os.getpid(), "best_epoch": best_epoch, "elapsed_this_run_seconds": report["elapsed_this_run_seconds"], "checkpoint": str(checkpoint.relative_to(ROOT))})
    print(json.dumps({"status": "completed", "checkpoint": str(checkpoint), "test": report["test"], "alert_gate": gate}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/processed/security_rgb_v1/manifest.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models/security_rgb/resnet18_v1")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260922)
    parser.add_argument("--maximum-false-positive-rate", type=float, default=0.01)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.manifest = args.manifest.resolve()
    if args.epochs < 1 or args.batch_size < 1 or args.image_size < 64 or args.num_workers < 0:
        parser.error("invalid training dimensions")
    train(args)


if __name__ == "__main__":
    main()
