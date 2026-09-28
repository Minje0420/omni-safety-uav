#!/usr/bin/env python3
"""Run the real detector, pose, tracker, and action adapter on one GPU image."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import torch

from omni_safety.capture_protocol import (
    CaptureEnvelope,
    CompressedCameraFrame,
    UavPose,
)
from omni_safety.openmmlab_backend import OpenMMLabVisionAdapter
from omni_safety.perception_runtime_config import (
    check_perception_readiness,
    load_perception_runtime_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE = PROJECT_ROOT / (
    "data/derived/youtube_gdd_fisheye_360/images/test/000001.jpg"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "logs/evaluation/openmmlab/runtime_smoke.json"


def _inside_project(value: str | Path, name: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()
    if not path.is_relative_to(PROJECT_ROOT):
        raise ValueError(f"{name} must be inside the project root")
    return path


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _capture(image_path: Path, sequence: int) -> CaptureEnvelope:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot decode smoke image: {image_path}")
    height, width = image.shape[:2]
    encoding = image_path.suffix.lower().lstrip(".")
    if encoding == "jpg":
        encoding = "jpeg"
    return CaptureEnvelope(
        capture_id=f"openmmlab-smoke-{sequence}",
        sequence=sequence,
        capture_monotonic_ns=sequence * 100_000_000,
        calibration_id="smoke-2d-only",
        pose=UavPose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
        odometry_quality=100,
        images=(
            CompressedCameraFrame(
                "cam0",
                width,
                height,
                encoding,
                0,
                image_path.read_bytes(),
            ),
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/perception.json")
    parser.add_argument("--image", default=str(DEFAULT_IMAGE))
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    arguments = parser.parse_args()

    image_path = _inside_project(arguments.image, "image")
    output_path = _inside_project(arguments.output, "output")
    config = load_perception_runtime_config(
        arguments.config, project_root=PROJECT_ROOT
    )
    readiness = check_perception_readiness(config, require_calibration=False)
    if not readiness.ready:
        raise RuntimeError(readiness.explain())
    if arguments.frames < config.thresholds.action_minimum_track_frames:
        raise ValueError(
            "frames must cover thresholds.action_minimum_track_frames "
            f"({config.thresholds.action_minimum_track_frames})"
        )

    compatibility_variable = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    environment_before = os.environ.get(compatibility_variable)
    torch.cuda.synchronize()
    started = time.perf_counter()
    adapter = OpenMMLabVisionAdapter(config)
    torch.cuda.synchronize()
    initialization_seconds = time.perf_counter() - started
    environment_after = os.environ.get(compatibility_variable)

    frame_reports = []
    latencies = []
    for sequence in range(1, arguments.frames + 1):
        capture = _capture(image_path, sequence)
        torch.cuda.synchronize()
        started = time.perf_counter()
        results = adapter.infer_2d(capture)
        torch.cuda.synchronize()
        latency = time.perf_counter() - started
        latencies.append(latency)
        tracks = [track for result in results for track in result.tracks]
        objects = [item for result in results for item in result.objects]
        frame_reports.append(
            {
                "sequence": sequence,
                "latency_seconds": latency,
                "track_count": len(tracks),
                "object_count": len(objects),
                "actions": [asdict(track.actions) for track in tracks],
            }
        )

    minimum = config.thresholds.action_minimum_track_frames
    all_frames_detected = all(
        frame["track_count"] > 0 and frame["object_count"] > 0
        for frame in frame_reports
    )
    temporal_action_executed = any(
        action["unknown"] < 1.0
        for frame in frame_reports[minimum - 1 :]
        for action in frame["actions"]
    )
    environment_restored = environment_after == environment_before
    passed = all_frames_detected and temporal_action_executed and environment_restored
    steady = latencies[1:] if len(latencies) > 1 else latencies
    report = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "passed" if passed else "failed",
        "scope": "2D detector/pose/ByteTrack/action adapter; no metric depth or 3D backend",
        "device": {
            "configured": config.device,
            "name": torch.cuda.get_device_name(0),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
        },
        "image": str(image_path.relative_to(PROJECT_ROOT)),
        "frames": arguments.frames,
        "initialization_seconds": initialization_seconds,
        "latency_seconds": {
            "first_frame": latencies[0],
            "steady_p50": _percentile(steady, 0.50),
            "steady_p95": _percentile(steady, 0.95),
            "steady_p99": _percentile(steady, 0.99),
        },
        "checks": {
            "all_frames_have_person_and_object": all_frames_detected,
            "temporal_action_executed": temporal_action_executed,
            "checkpoint_compatibility_environment_restored": environment_restored,
        },
        "frame_results": frame_reports,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary.replace(output_path)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"wrote {output_path.relative_to(PROJECT_ROOT)}")
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
