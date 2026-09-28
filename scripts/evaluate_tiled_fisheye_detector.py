#!/usr/bin/env python3
"""Evaluate full-frame plus overlapping horizontal tiles on fisheye COCO data."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import torch
from mmdet.apis import inference_detector, init_detector
from mmengine.fileio import dump
from torchvision.ops import batched_nms


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _inside_project(value: str | Path, name: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()
    if not path.is_relative_to(PROJECT_ROOT):
        raise ValueError(f"{name} must be inside the project root")
    return path


def _horizontal_tiles(
    width: int, height: int, overlap_fraction: float
) -> tuple[tuple[int, int, int, int, float, float], ...]:
    """Return square tiles with non-overlapping center ownership intervals."""

    if width <= height or width / height < 1.25:
        return ()
    tile_size = height
    target_stride = max(1, int(round(tile_size * (1.0 - overlap_fraction))))
    last_start = width - tile_size
    interval_count = max(1, int(last_start / target_stride + 0.5))
    starts = sorted(
        {
            int(round(last_start * index / interval_count))
            for index in range(interval_count + 1)
        }
    )
    ownership_boundaries = [0.0]
    for left, right in zip(starts, starts[1:]):
        overlap_start = float(right)
        overlap_end = float(left + tile_size)
        ownership_boundaries.append(0.5 * (overlap_start + overlap_end))
    ownership_boundaries.append(float(width))
    return tuple(
        (
            start,
            0,
            start + tile_size,
            height,
            ownership_boundaries[index],
            ownership_boundaries[index + 1],
        )
        for index, start in enumerate(starts)
    )


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _infer_window(model, image, offset_x: int, ownership: tuple[float, float] | None):
    result = inference_detector(model, image)
    instances = result.pred_instances.cpu()
    boxes = instances.bboxes.clone()
    scores = instances.scores.clone()
    labels = instances.labels.clone()
    boxes[:, 0] += offset_x
    boxes[:, 2] += offset_x
    if ownership is not None and len(boxes):
        centers = 0.5 * (boxes[:, 0] + boxes[:, 2])
        lower, upper = ownership
        keep = (centers >= lower) & (centers <= upper)
        boxes = boxes[keep]
        scores = scores[keep]
        labels = labels[keep]
    return boxes, scores, labels


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="models/configs/mmdetection/rtmdet_tiny_youtube_gdd_fisheye_eval.py",
    )
    parser.add_argument(
        "--checkpoint",
        default="models/trained/rtmdet_tiny_youtube_gdd_fisheye_360/best.pth",
    )
    parser.add_argument(
        "--annotations",
        default="data/derived/youtube_gdd_fisheye_360/coco/test.json",
    )
    parser.add_argument(
        "--output",
        default="logs/evaluation/openmmlab/fisheye_detector_tiled_predictions.pkl",
    )
    parser.add_argument(
        "--timing-output",
        default="logs/evaluation/openmmlab/fisheye_detector_tiled_timing.json",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tile-overlap", type=float, default=0.25)
    parser.add_argument("--tile-score-threshold", type=float, default=0.01)
    parser.add_argument("--nms-iou", type=float, default=0.65)
    parser.add_argument("--max-per-image", type=int, default=300)
    arguments = parser.parse_args()
    if not 0.0 <= arguments.tile_overlap < 0.75:
        raise ValueError("--tile-overlap must be in [0, 0.75)")
    if not 0.0 <= arguments.tile_score_threshold <= 1.0:
        raise ValueError("--tile-score-threshold must be in [0, 1]")
    if arguments.max_per_image <= 0:
        raise ValueError("--max-per-image must be positive")

    config = _inside_project(arguments.config, "config")
    checkpoint = _inside_project(arguments.checkpoint, "checkpoint")
    annotations = _inside_project(arguments.annotations, "annotations")
    output = _inside_project(arguments.output, "output")
    timing_output = _inside_project(arguments.timing_output, "timing output")
    dataset = json.loads(annotations.read_text(encoding="utf-8"))
    images = sorted(dataset["images"], key=lambda item: int(item["id"]))

    model = init_detector(str(config), str(checkpoint), device=arguments.device)
    reports = []
    latencies = []
    window_counts = []
    for item in images:
        image_path = _inside_project(item["file_name"], "COCO image")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot decode image: {image_path}")
        height, width = image.shape[:2]
        if (width, height) != (int(item["width"]), int(item["height"])):
            raise ValueError(f"COCO dimensions do not match image: {image_path}")

        if arguments.device.startswith("cuda"):
            torch.cuda.synchronize()
        started = time.perf_counter()
        pieces = [_infer_window(model, image, 0, None)]
        tiles = _horizontal_tiles(width, height, arguments.tile_overlap)
        for left, top, right, bottom, own_left, own_right in tiles:
            boxes, scores, labels = _infer_window(
                model,
                image[top:bottom, left:right],
                left,
                (own_left, own_right),
            )
            keep = scores >= arguments.tile_score_threshold
            pieces.append((boxes[keep], scores[keep], labels[keep]))
        if arguments.device.startswith("cuda"):
            torch.cuda.synchronize()
        latencies.append(time.perf_counter() - started)
        window_counts.append(1 + len(tiles))

        boxes = torch.cat([piece[0] for piece in pieces], dim=0)
        scores = torch.cat([piece[1] for piece in pieces], dim=0)
        labels = torch.cat([piece[2] for piece in pieces], dim=0)
        if len(boxes):
            boxes[:, 0::2].clamp_(0.0, float(width))
            boxes[:, 1::2].clamp_(0.0, float(height))
            positive = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            boxes, scores, labels = boxes[positive], scores[positive], labels[positive]
            keep = batched_nms(boxes, scores, labels, arguments.nms_iou)
            keep = keep[: arguments.max_per_image]
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]

        reports.append(
            {
                "img_id": int(item["id"]),
                "img_shape": (height, width),
                "pad_shape": (height, width),
                "ori_shape": (height, width),
                "scale_factor": (1.0, 1.0),
                "batch_input_shape": (height, width),
                "img_path": str(image_path.relative_to(PROJECT_ROOT)),
                "pred_instances": {
                    "bboxes": boxes.cpu(),
                    "scores": scores.cpu(),
                    "labels": labels.cpu(),
                },
            }
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    dump(reports, output)
    timing = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "device": arguments.device,
        "image_count": len(images),
        "tile_overlap": arguments.tile_overlap,
        "tile_score_threshold": arguments.tile_score_threshold,
        "nms_iou": arguments.nms_iou,
        "window_count": {
            "minimum": min(window_counts),
            "maximum": max(window_counts),
        },
        "latency_seconds": {
            "p50": _percentile(latencies, 0.50),
            "p95": _percentile(latencies, 0.95),
            "p99": _percentile(latencies, 0.99),
        },
        "output": str(output.relative_to(PROJECT_ROOT)),
    }
    timing_output.parent.mkdir(parents=True, exist_ok=True)
    temporary = timing_output.with_suffix(timing_output.suffix + ".tmp")
    temporary.write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, timing_output)
    print(json.dumps(timing, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
