#!/usr/bin/env python3
"""Train a four-class CCTV action-direction proxy; FORWARD is not camera-directed."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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
from security_rgb.model import checkpoint_digest, image_transform, load_model, save_checkpoint, write_json

CLASSES = ("ordinary", "firearm_carrying", "aim_forward_proxy", "aim_floor")
FORWARD = frozenset({"PAH6", "PAH8", "PAW2", "PAW4", "PAW6"})
FLOOR = frozenset({"PAH5", "PAH7", "PAW1", "PAW5"})


def target_label(row: dict) -> str | None:
    code = row["action_code"]
    if code in FORWARD:
        return "aim_forward_proxy"
    if code in FLOOR:
        return "aim_floor"
    if row["label"] in CLASSES[:2]:
        return row["label"]
    return None


def make_splits(manifest: dict):
    rows = {split: [] for split in ("train", "validation", "test")}
    for item in manifest["items"]:
        label = target_label(item)
        if item["split"] in rows and label is not None:
            rows[item["split"]].append({**item, "direction_label": label})
    groups = defaultdict(set)
    subjects = defaultdict(set)
    for split, items in rows.items():
        if set(row["direction_label"] for row in items) != set(CLASSES):
            raise ValueError(f"missing direction proxy class in {split}")
        for row in items:
            groups[(row["source"], row["group"])].add(split)
            if row["subject"] is not None:
                subjects[row["subject"]].add(split)
    if any(len(value) != 1 for value in groups.values()) or any(len(value) != 1 for value in subjects.values()):
        raise ValueError("split leakage in proxy training")
    return rows


class DirectionImages(Dataset):
    def __init__(self, rows: list[dict], size: int, training: bool):
        self.rows = rows
        self.transform = image_transform(size, training=training)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = (ROOT / row["path"]).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError("image outside project")
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        return self.transform(image), CLASSES.index(row["direction_label"]), index


def softmax(logits, temperature=1.0):
    z = np.asarray(logits, dtype=np.float64) / temperature
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def measures(probability, labels, threshold=None):
    predicted = probability.argmax(axis=1)
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    np.add.at(confusion, (labels, predicted), 1)
    by_class = {}
    for index, name in enumerate(CLASSES):
        correct = int(confusion[index, index])
        support = int(confusion[index].sum())
        guessed = int(confusion[:, index].sum())
        precision = correct / guessed if guessed else 0.0
        recall = correct / support if support else 0.0
        by_class[name] = {"support": support, "precision": precision, "recall": recall,
                          "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}
    result = {"images": len(labels), "accuracy": float(np.mean(predicted == labels)),
              "macro_f1": float(np.mean([item["f1"] for item in by_class.values()])),
              "by_class": by_class, "confusion_truth_rows": confusion.tolist()}
    if threshold is not None:
        alert = probability[:, 2] >= threshold
        result["forward_proxy_review"] = {name: {"count": int(alert[labels == index].sum()),
                                                   "support": int((labels == index).sum()),
                                                   "rate": float(alert[labels == index].mean()) if (labels == index).any() else None}
                                          for index, name in enumerate(CLASSES)}
    return result


def clip_measures(probability, rows, threshold):
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        if row["source"] == "firearm_actions_v2":
            grouped[row["group"]].append(index)
    mean_scores, targets = [], []
    for indices in grouped.values():
        labels = {rows[index]["direction_label"] for index in indices}
        if len(labels) != 1:
            raise ValueError("mixed clip labels")
        mean_scores.append(probability[indices].mean(axis=0))
        targets.append(CLASSES.index(next(iter(labels))))
    return measures(np.array(mean_scores), np.array(targets), threshold)


@torch.inference_mode()
def infer(model, loader, device):
    model.eval()
    logits, targets, indices = [], [], []
    for images, labels, batch_indices in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            output = model(images.to(device, non_blocking=True))
        logits.append(output.float().cpu().numpy())
        targets.append(labels.numpy())
        indices.append(batch_indices.numpy())
    order = np.argsort(np.concatenate(indices))
    return np.concatenate(logits)[order], np.concatenate(targets)[order]


def calibrate(logits, labels, fpr_max):
    candidates = np.geomspace(0.25, 8.0, 151)
    losses = [-np.log(np.maximum(softmax(logits, temp)[np.arange(len(labels)), labels], 1e-12)).mean()
              for temp in candidates]
    temperature = float(candidates[int(np.argmin(losses))])
    probs = softmax(logits, temperature)
    forward = labels == 2
    negative = ~forward
    thresholds = np.unique(np.concatenate(([1.0], np.nextafter(probs[:, 2], np.inf))))
    feasible = [(float((probs[forward, 2] >= threshold).mean()), float(threshold))
                for threshold in thresholds if float((probs[negative, 2] >= threshold).mean()) <= fpr_max]
    recall, threshold = max(feasible, key=lambda pair: (pair[0], -pair[1]))
    return {"temperature": temperature, "validation_nll": float(min(losses)),
            "forward_review_threshold": threshold, "validation_forward_recall": recall,
            "maximum_validation_negative_fpr": fpr_max,
            "meaning": "Forward means horizontally forward in source action taxonomy; not aimed at camera"}


def train(args):
    torch.set_num_threads(8)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    root = args.output_dir.resolve()
    if not root.is_relative_to(ROOT / "models/security_rgb"):
        raise ValueError("model output outside models/security_rgb")
    if root.exists() and any(root.iterdir()) and not args.resume:
        raise FileExistsError("model output already exists; choose a new directory or --resume")
    root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text())
    splits = make_splits(manifest)
    manifest_sha = checkpoint_digest(args.manifest)["sha256"]
    counts = {name: dict(Counter(row["direction_label"] for row in rows)) for name, rows in splits.items()}
    base = args.base_model.resolve()
    old_model, old_metadata = load_model(base, torch.device("cpu"))
    if old_metadata["preprocessing"] != manifest["preprocessing"]:
        raise ValueError("person crop specification differs from pretrained base")
    model = models.resnet18(weights=None)
    previous = old_model.state_dict()
    for key in ("fc.weight", "fc.bias"):
        previous.pop(key)
    model.load_state_dict(previous, strict=False)
    model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
    model.to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.fc.parameters(), "lr": args.learning_rate * 5},
        {"params": [parameter for name, parameter in model.named_parameters() if not name.startswith("fc.")],
         "lr": args.learning_rate},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    generator = torch.Generator().manual_seed(args.seed)
    train_count = Counter((row["direction_label"], row["source"]) for row in splits["train"])
    sources_per_class = Counter(name for name, _ in train_count)
    weights = [1.0 / (train_count[(row["direction_label"], row["source"])] *
                      sources_per_class[row["direction_label"]]) for row in splits["train"]]
    sampler = WeightedRandomSampler(weights, len(weights), generator=generator, replacement=True)
    loaders = {name: DataLoader(DirectionImages(rows, args.image_size, name == "train"),
                                batch_size=args.batch_size, sampler=sampler if name == "train" else None,
                                num_workers=args.num_workers, pin_memory=device.type == "cuda",
                                persistent_workers=args.num_workers > 0)
               for name, rows in splits.items()}
    run = {"task": "security_camera_forward_aim_proxy", "classes": list(CLASSES),
           "label_warning": "No camera-directed ground truth exists in this dataset; forward is not camera aiming.",
           "source_manifest": str(args.manifest.relative_to(ROOT)), "source_manifest_sha256": manifest_sha,
           "base_checkpoint": str(base.relative_to(ROOT)), "base_checkpoint_sha256": checkpoint_digest(base)["sha256"],
           "image_size": args.image_size, "preprocessing": manifest["preprocessing"],
           "split_counts": counts, "epochs": args.epochs, "seed": args.seed,
           "physical_gpu_visible": os.environ.get("CUDA_VISIBLE_DEVICES", "unset")}
    write_json(root / "run.json", run)
    first_epoch, best_score, best_epoch, history = 1, -1.0, 0, []
    if args.resume:
        previous_run = torch.load(root / "last.pt", map_location="cpu", weights_only=True)
        if previous_run["source_manifest_sha256"] != manifest_sha or previous_run["epochs"] != args.epochs:
            raise ValueError("resume manifest or schedule differs")
        model.load_state_dict(previous_run["model_state"])
        optimizer.load_state_dict(previous_run["optimizer"])
        scheduler.load_state_dict(previous_run["scheduler"])
        scaler.load_state_dict(previous_run["scaler"])
        generator.set_state(previous_run["sampler_state"])
        first_epoch = previous_run["epoch"] + 1
        best_score, best_epoch, history = previous_run["best_score"], previous_run["best_epoch"], previous_run["history"]
    started = time.monotonic()
    for epoch in range(first_epoch, args.epochs + 1):
        epoch_started = time.monotonic()
        model.train()
        loss_total, seen = 0.0, 0
        for images, targets, _ in loaders["train"]:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = torch.nn.functional.cross_entropy(model(images), targets, label_smoothing=0.04)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            loss_total += float(loss.detach()) * len(targets)
            seen += len(targets)
        scheduler.step()
        val_logits, val_labels = infer(model, loaders["validation"], device)
        validation = measures(softmax(val_logits), val_labels)
        score = validation["macro_f1"]
        if score > best_score:
            best_score, best_epoch = score, epoch
            save_checkpoint(root / "best_raw.pt", {**run, "epoch": epoch,
                            "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                            "validation_uncalibrated": validation})
        duration = time.monotonic() - epoch_started
        recent = [row["epoch_seconds"] for row in history[-4:]] + [duration]
        eta = float(np.mean(recent)) * (args.epochs - epoch) + max(15.0, float(np.mean(recent)))
        progress = {"status": "training", "pid": os.getpid(), "epoch": epoch, "epochs": args.epochs,
                    "train_loss": loss_total / seen, "validation_macro_f1": score, "best_epoch": best_epoch,
                    "epoch_seconds": duration, "eta_seconds": eta,
                    "estimated_finish_utc": (datetime.now(timezone.utc) + timedelta(seconds=eta)).isoformat(),
                    "peak_allocated_vram_mib": torch.cuda.max_memory_allocated(device) / 1048576
                    if device.type == "cuda" else 0}
        history.append(progress)
        save_checkpoint(root / "last.pt", {"model_state": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                        "sampler_state": generator.get_state(), "source_manifest_sha256": manifest_sha,
                        "epochs": args.epochs, "epoch": epoch, "best_score": best_score,
                        "best_epoch": best_epoch, "history": history})
        write_json(root / "progress.json", progress)
        print(json.dumps(progress), flush=True)
    write_json(root / "progress.json", {"status": "calibrating", "pid": os.getpid(), "best_epoch": best_epoch})
    best = torch.load(root / "best_raw.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(best["model_state"])
    validation_logits, validation_labels = infer(model, loaders["validation"], device)
    calibration = calibrate(validation_logits, validation_labels, args.maximum_false_positive_rate)
    checkpoint = root / "model.pt"
    save_checkpoint(checkpoint, {**run, "model_state": best["model_state"], "best_epoch": best_epoch,
                    "calibration": calibration})
    write_json(Path(str(checkpoint) + ".json"), checkpoint_digest(checkpoint))
    test_logits, test_labels = infer(model, loaders["test"], device)
    for name, logits, labels in (("validation", validation_logits, validation_labels), ("test", test_logits, test_labels)):
        np.savez_compressed(root / f"{name}_predictions.npz", logits=logits, labels=labels)
    threshold = calibration["forward_review_threshold"]
    val_probs = softmax(validation_logits, calibration["temperature"])
    test_probs = softmax(test_logits, calibration["temperature"])
    test = measures(test_probs, test_labels, threshold)
    by_subject = {}
    for subject in sorted({row["subject"] for row in splits["test"] if row["subject"] is not None}):
        selected = np.array([row["subject"] == subject for row in splits["test"]])
        by_subject[subject] = measures(test_probs[selected], test_labels[selected], threshold)
    report = {**run, "status": "completed", "best_epoch": best_epoch, "calibration": calibration,
              "validation": measures(val_probs, validation_labels, threshold), "test": test,
              "test_action_clips": clip_measures(test_probs, splits["test"], threshold),
              "test_by_subject": by_subject, "history": history,
              "elapsed_seconds": time.monotonic() - started,
              "limit": "This experiment recognizes the source dataset's forward versus floor action code. It has no label or validated 95% metric for aiming at a camera."}
    write_json(root / "metrics.json", report)
    write_json(root / "progress.json", {"status": "completed", "pid": os.getpid(), "best_epoch": best_epoch,
                 "checkpoint": str(checkpoint.relative_to(ROOT)), "elapsed_seconds": report["elapsed_seconds"]})
    print(json.dumps({"status": "completed", "checkpoint": str(checkpoint), "test": test,
                      "test_action_clips": report["test_action_clips"], "elapsed_seconds": report["elapsed_seconds"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/processed/security_rgb_regions_v1/manifest.json")
    parser.add_argument("--base-model", type=Path, default=ROOT / "models/security_rgb/resnet18_regions_v1/model.pt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models/security_rgb/direction_proxy_v1")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--maximum-false-positive-rate", type=float, default=0.05)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.manifest = args.manifest.resolve()
    if args.epochs < 1 or args.batch_size < 1 or args.image_size < 64 or args.num_workers < 0:
        parser.error("invalid training dimensions")
    if not 0 <= args.maximum_false_positive_rate < 1:
        parser.error("invalid false positive rate")
    train(args)


if __name__ == "__main__":
    main()
