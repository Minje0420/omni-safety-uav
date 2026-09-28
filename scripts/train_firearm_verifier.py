#!/usr/bin/env python3
"""Train and calibrate the second-stage firearm proposal verifier."""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

from omni_safety.firearm_verifier import (
    VERIFIER_CLASSES,
    FirearmCropDataset,
    binary_metrics,
    build_resnet18_verifier,
    calibrate_threshold,
    load_verifier_splits,
    write_checkpoint_with_sidecar,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def transforms():
    import torch
    from torchvision.transforms import v2

    normalize = v2.Normalize(
        mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
    )
    train = v2.Compose(
        [
            v2.RandomResizedCrop((224, 224), scale=(0.70, 1.0), antialias=True),
            v2.RandomHorizontalFlip(),
            v2.RandomRotation(degrees=(-180.0, 180.0)),
            v2.RandomPerspective(distortion_scale=0.20, p=0.35),
            v2.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            normalize,
        ]
    )
    evaluate = v2.Compose(
        [
            v2.Resize((224, 224), antialias=True),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            normalize,
        ]
    )
    return train, evaluate


def infer(model, loader, device):
    import torch

    model.eval()
    probabilities = []
    labels = []
    total_loss = 0.0
    criterion = torch.nn.CrossEntropyLoss()
    with torch.inference_mode():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = model(inputs)
            total_loss += float(criterion(logits, targets)) * len(targets)
            probabilities.extend(float(value) for value in logits.softmax(dim=1)[:, 1].cpu())
            labels.extend(int(value) for value in targets.cpu())
    return total_loss / len(labels), probabilities, labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--minimum-recall", type=float, default=0.95)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260921)
    parser.add_argument("--max-items-per-split", type=int)
    parser.add_argument(
        "--output-dir", default="models/trained/firearm_verifier"
    )
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.num_workers < 0:
        parser.error("epochs/batch size must be positive and workers non-negative")

    import numpy as np
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    splits = load_verifier_splits(
        PROJECT_ROOT, maximum_items_per_split=args.max_items_per_split
    )
    train_transform, eval_transform = transforms()
    datasets = {
        "train": FirearmCropDataset(splits["train"], train_transform),
        "validation": FirearmCropDataset(splits["validation"], eval_transform),
        "test": FirearmCropDataset(splits["test"], eval_transform),
    }
    train_labels = [VERIFIER_CLASSES.index(item.label) for item in splits["train"]]
    counts = [train_labels.count(index) for index in range(len(VERIFIER_CLASSES))]
    sample_weights = [1.0 / counts[label] for label in train_labels]
    generator = torch.Generator().manual_seed(args.seed)
    sampler = WeightedRandomSampler(
        sample_weights, len(sample_weights), replacement=True, generator=generator
    )
    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=args.batch_size,
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=args.num_workers > 0,
        ),
        "validation": DataLoader(
            datasets["validation"],
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=args.num_workers > 0,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=args.num_workers > 0,
        ),
    }

    pretrained = PROJECT_ROOT / "models/pretrained/resnet18-f37072fd.pth"
    model = build_resnet18_verifier(pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = torch.nn.CrossEntropyLoss()
    output_dir = (PROJECT_ROOT / args.output_dir).resolve()
    if not output_dir.is_relative_to((PROJECT_ROOT / "models/trained").resolve()):
        parser.error("output directory must stay inside models/trained/")
    output_dir.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    durations = []
    best_score = -1.0
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.monotonic()
        model.train()
        train_loss = 0.0
        seen = 0
        for inputs, targets in loaders["train"]:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.detach()) * len(targets)
            seen += len(targets)
        scheduler.step()
        val_loss, probabilities, labels = infer(model, loaders["validation"], device)
        calibrated = calibrate_threshold(
            probabilities, labels, minimum_recall=args.minimum_recall
        )
        score = calibrated.specificity + calibrated.recall
        duration = time.monotonic() - epoch_started
        durations.append(duration)
        average = sum(durations) / len(durations)
        eta = average * (args.epochs - epoch)
        print(
            f"epoch={epoch}/{args.epochs} train_loss={train_loss / seen:.6f} "
            f"val_loss={val_loss:.6f} val_recall={calibrated.recall:.6f} "
            f"val_specificity={calibrated.specificity:.6f} "
            f"threshold={calibrated.threshold:.6f} epoch_s={duration:.1f} eta_s={eta:.1f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            write_checkpoint_with_sidecar(
                output_dir / "best.pth",
                {
                    "schema_version": 1,
                    "architecture": "torchvision.resnet18",
                    "classes": list(VERIFIER_CLASSES),
                    "model_state": model.state_dict(),
                    "threshold": calibrated.threshold,
                    "minimum_recall": args.minimum_recall,
                    "epoch": epoch,
                    "validation_metrics": asdict(calibrated),
                    "seed": args.seed,
                },
            )

    payload = torch.load(output_dir / "best.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model_state"])
    model.to(device)
    test_loss, probabilities, labels = infer(model, loaders["test"], device)
    test_metrics = binary_metrics(probabilities, labels, float(payload["threshold"]))
    report = {
        "schema_version": 1,
        "status": "completed",
        "architecture": "torchvision.resnet18",
        "classes": list(VERIFIER_CLASSES),
        "best_epoch": best_epoch,
        "epochs": args.epochs,
        "elapsed_s": time.monotonic() - started,
        "split_sizes": {name: len(value) for name, value in splits.items()},
        "training_class_counts": dict(zip(VERIFIER_CLASSES, counts)),
        "validation_metrics": payload["validation_metrics"],
        "test_loss": test_loss,
        "test_metrics": asdict(test_metrics),
        "deployment_note": (
            "Hard-negative proposal verifier only; real underbody-fisheye validation remains required."
        ),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
