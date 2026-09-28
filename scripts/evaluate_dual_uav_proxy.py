#!/usr/bin/env python3
"""Audit RGB classifier transfer to UAV rifle-replica versus umbrella frames.

This is an auxiliary object-presence domain check, not a camera-aim test.
Frames and synchronized drone views are correlated; report frame, viewpoint,
and capture-group counts separately rather than inflating independent support.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from predict_security_rgb import ROOT, SecurityRGBPredictor
from security_rgb.model import checkpoint_digest, write_json


FRAMES = ROOT / "data/raw/dual_uav/extracted/samples"
BASELINE = ROOT / "models/security_rgb/resnet18_regions_v1/end_to_end_test.json"


def discover_viewpoints(root: Path) -> list[dict]:
    viewpoints = []
    for directory in sorted(root.glob("drone*/*/*")):
        if not directory.is_dir():
            continue
        prefix = directory.name.split("_", 1)[0]
        if prefix not in {"real", "falso"}:
            raise ValueError(f"unrecognized Dual-UAV category: {directory.name}")
        images = sorted(directory.glob("frame_*.jpg"))
        if not images:
            raise ValueError(f"viewpoint clip has no frames: {directory}")
        viewpoints.append({
            "viewpoint_id": str(directory.relative_to(root)),
            "capture_group_id": f"{directory.parent.name}/{directory.name}",
            "source_category": prefix,
            "drone": directory.parent.parent.name,
            "angle_deg": int(directory.parent.name),
            "images": images,
        })
    if not viewpoints or {item["source_category"] for item in viewpoints} != {"real", "falso"}:
        raise ValueError("both replica and umbrella viewpoints are required")
    return viewpoints


def binary_metrics(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("empty proxy evaluation group")
    true_positive = sum(row["source_category"] == "real" and row["predicted_replica"] for row in rows)
    false_negative = sum(row["source_category"] == "real" and not row["predicted_replica"] for row in rows)
    true_negative = sum(row["source_category"] == "falso" and not row["predicted_replica"] for row in rows)
    false_positive = sum(row["source_category"] == "falso" and row["predicted_replica"] for row in rows)
    positive = true_positive + false_negative
    negative = true_negative + false_positive
    return {
        "count": len(rows), "rifle_replica": positive, "umbrella": negative,
        "true_positive": true_positive, "false_negative": false_negative,
        "true_negative": true_negative, "false_positive": false_positive,
        "replica_recall": true_positive / positive if positive else None,
        "umbrella_false_positive_rate": false_positive / negative if negative else None,
        "accuracy": (true_positive + true_negative) / len(rows),
    }


def summarize(viewpoints: list[dict], frame_rows: list[dict]) -> dict:
    by_view = defaultdict(list)
    for row in frame_rows:
        by_view[row["viewpoint_id"]].append(row)
    view_rows = []
    for item in viewpoints:
        rows = by_view[item["viewpoint_id"]]
        probability = float(np.mean([row["replica_probability"] for row in rows]))
        view_rows.append({
            "viewpoint_id": item["viewpoint_id"], "capture_group_id": item["capture_group_id"],
            "source_category": item["source_category"], "drone": item["drone"],
            "angle_deg": item["angle_deg"], "frames": len(rows),
            "mean_replica_probability": probability,
            "predicted_replica": probability >= 0.5,
            "person_found_frames": sum(row["person_found"] for row in rows),
        })
    capture_rows = capture_group_rows(view_rows)
    return {
        "frame_metrics": binary_metrics(frame_rows),
        "viewpoint_metrics": binary_metrics(view_rows),
        "capture_group_metrics": binary_metrics(capture_rows),
        "by_viewpoint_geometry": {
            f"{drone}/{angle}": binary_metrics([
                row for row in view_rows if row["drone"] == drone and row["angle_deg"] == angle
            ])
            for drone, angle in sorted({(row["drone"], row["angle_deg"]) for row in view_rows})
        },
        "viewpoints": view_rows,
        "capture_groups": capture_rows,
    }


def capture_group_rows(view_rows: list[dict]) -> list[dict]:
    """Pair synchronized drones at one angle, never merge distinct angle setups."""
    by_capture = defaultdict(list)
    for row in view_rows:
        by_capture[row["capture_group_id"]].append(row)
    capture_rows = []
    for name, rows in sorted(by_capture.items()):
        categories = {row["source_category"] for row in rows}
        if len(categories) != 1:
            raise ValueError(f"capture group has conflicting categories: {name}")
        frames = sum(row["frames"] for row in rows)
        probability = sum(row["mean_replica_probability"] * row["frames"] for row in rows) / frames
        capture_rows.append({
            "capture_group_id": name, "source_category": next(iter(categories)),
            "viewpoints": len(rows), "frames": frames,
            "mean_replica_probability": probability,
            "predicted_replica": probability >= 0.5,
        })
    return capture_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "models/security_rgb/resnet18_regions_v1/model.pt")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "logs/evaluation/dual_uav_proxy_v2.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--reuse-report", type=Path,
                        help="Reaggregate existing scored viewpoints without repeating GPU inference")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "logs/evaluation"):
        parser.error("output must stay under logs/evaluation")
    if output.exists():
        raise FileExistsError("proxy evaluation output exists; preserve the original result")
    if args.reuse_report is not None:
        prior_path = args.reuse_report.resolve()
        if not prior_path.is_relative_to(ROOT / "logs/evaluation"):
            parser.error("reused report must stay under logs/evaluation")
        prior = json.loads(prior_path.read_text(encoding="utf-8"))
        if prior.get("status") != "completed" or "viewpoints" not in prior:
            raise ValueError("reused report lacks completed viewpoint predictions")
        view_rows = [dict(row) for row in prior["viewpoints"]]
        for row in view_rows:
            row["capture_group_id"] = f"{row['angle_deg']}/{Path(row['viewpoint_id']).name}"
            row.pop("recording_id", None)
        capture_rows = capture_group_rows(view_rows)
        prior.pop("physical_recording_metrics", None)
        prior.pop("physical_recordings", None)
        prior["viewpoints"] = view_rows
        prior["capture_group_metrics"] = binary_metrics(capture_rows)
        prior["capture_groups"] = capture_rows
        prior["capture_grouping_rule"] = "angle/folder basename; synchronized drone views paired, distinct angle setups separate; still one actor"
        prior["reaggregation_source"] = {
            "path": str(prior_path.relative_to(ROOT)),
            "digest": checkpoint_digest(prior_path),
        }
        write_json(output, prior)
        print(json.dumps({"status": "completed", "output": str(output),
                          "capture_group_metrics": prior["capture_group_metrics"]}), flush=True)
        return
    viewpoints = discover_viewpoints(FRAMES)
    count = sum(len(item["images"]) for item in viewpoints)
    previous = json.loads(BASELINE.read_text(encoding="utf-8"))
    seconds_per_frame = previous["elapsed_seconds"] / previous["test"]["frame_or_image"]["sample_count"]
    estimate_seconds = seconds_per_frame * count + 30.0
    started_utc = datetime.now(timezone.utc)
    print(json.dumps({
        "status": "starting", "frames": count, "viewpoint_clips": len(viewpoints),
        "baseline_seconds_per_frame": seconds_per_frame,
        "estimated_duration_seconds": estimate_seconds,
        "estimated_finish_utc": (started_utc + timedelta(seconds=estimate_seconds)).isoformat(),
    }), flush=True)
    torch.set_num_threads(8)
    started = time.monotonic()
    predictor = SecurityRGBPredictor(args.checkpoint, args.device)
    frame_rows = []
    durations = []
    for viewpoint in viewpoints:
        for path in viewpoint["images"]:
            prediction = predictor(path)
            replica_probability = (prediction["probabilities"]["firearm_carrying"]
                                   + prediction["probabilities"]["aiming_like"])
            frame_rows.append({
                "viewpoint_id": viewpoint["viewpoint_id"],
                "capture_group_id": viewpoint["capture_group_id"],
                "source_category": viewpoint["source_category"],
                "replica_probability": replica_probability,
                "predicted_replica": replica_probability >= 0.5,
                "person_found": bool(prediction["person_region"] and
                                     prediction["person_region"]["person_found"]),
            })
            durations.append(prediction["image_pipeline_ms"])
    summary = summarize(viewpoints, frame_rows)
    source_manifest = ROOT / "data/raw/dual_uav/source_manifest.json"
    result = {
        "status": "completed", "scope": "auxiliary UAV RGB replica-versus-umbrella transfer only; not fisheye, camera aim, pistol, launcher, or field reliability",
        "label_semantics": {"real": "rifle replica present", "falso": "umbrella present"},
        "decision_rule": "mean(P(firearm_carrying)+P(aiming_like)) >= 0.5; fixed before evaluation",
        "capture_grouping_rule": "angle/folder basename; synchronized drone views paired, distinct angle setups separate; still one actor",
        "checkpoint": str(args.checkpoint.resolve().relative_to(ROOT)),
        "checkpoint_digest": checkpoint_digest(args.checkpoint),
        "source_manifest": str(source_manifest.relative_to(ROOT)),
        "source_manifest_digest": checkpoint_digest(source_manifest),
        "physical_gpu_visible": os.environ.get("CUDA_VISIBLE_DEVICES", "unset"),
        "device": args.device, "frames": count, "viewpoint_clips": len(viewpoints),
        "person_found_frames": sum(row["person_found"] for row in frame_rows),
        "person_found_frame_rate": float(np.mean([row["person_found"] for row in frame_rows])),
        "per_image_pipeline_ms": {"p50": float(np.median(durations)),
                                  "p95": float(np.percentile(durations, 95))},
        "elapsed_seconds": time.monotonic() - started,
        **summary,
    }
    write_json(output, result)
    print(json.dumps({
        "status": "completed", "output": str(output),
        "elapsed_seconds": result["elapsed_seconds"],
        "capture_group_metrics": result["capture_group_metrics"],
    }), flush=True)


if __name__ == "__main__":
    main()
