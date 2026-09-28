#!/usr/bin/env python3
"""Extract reviewed camera-target video events into a provenance-checked RGB manifest.

This tool does not infer labels. Every event label must be supplied from a reviewed
capture record; a source action code such as Forward is not accepted as evidence.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from validate_camera_aim_manifest import LABELS, ROOT, SPLITS, TARGETS, digest, valid_object_type, validate_rows
from security_rgb.model import write_json

RAW_ROOT = ROOT / "data/raw/camera_target"
DEFAULT_OUTPUT_ROOT = ROOT / "data/processed/camera_target_v1"
DEFAULT_MANIFEST = ROOT / "data/annotations/camera_target/manifest.json"
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
REQUIRED = ("video_path", "clip_id", "subject_id", "session_id", "camera_setup_id",
            "camera_id", "reviewer_id", "split", "label", "observed_target", "start_s", "end_s")


def probe_duration(video: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(video)],
        capture_output=True, text=True, check=True,
    )
    duration = float(result.stdout.strip())
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"invalid video duration: {video}")
    return duration


def validate_clips(clips: list[dict]) -> list[tuple[dict, Path, str]]:
    if not clips:
        raise ValueError("no reviewed camera-target video events")
    prepared = []
    counts = {split: Counter() for split in SPLITS}
    clip_ids = set()
    person_splits = defaultdict(set)
    session_splits = defaultdict(set)
    source_splits = defaultdict(set)
    video_metadata = {}
    viewpoints = set()
    for index, clip in enumerate(clips):
        if any(clip.get(key) is None or clip.get(key) == "" for key in REQUIRED):
            raise ValueError(f"missing reviewed event field in clip {index}")
        if not IDENTIFIER.fullmatch(clip["clip_id"]):
            raise ValueError(f"unsafe clip_id in clip {index}")
        if clip["clip_id"] in clip_ids:
            raise ValueError(f"duplicate clip_id: {clip['clip_id']}")
        clip_ids.add(clip["clip_id"])
        split, label = clip["split"], clip["label"]
        if split not in SPLITS or label not in LABELS or clip["observed_target"] != TARGETS[label]:
            raise ValueError(f"unsupported or inconsistent reviewed target in clip {index}")
        viewpoint = clip.get("viewpoint_type", "fixed_rgb")
        if viewpoint not in {"fixed_rgb", "underbody_fisheye"}:
            raise ValueError(f"unsupported camera viewpoint in clip {index}")
        viewpoints.add(viewpoint)
        start, end = float(clip["start_s"]), float(clip["end_s"])
        if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end or end - start < 0.2:
            raise ValueError(f"invalid event time interval in clip {index}")
        video = (ROOT / clip["video_path"]).resolve()
        allowed_root = RAW_ROOT if viewpoint == "fixed_rgb" else ROOT / "data/raw/own_fisheye"
        if not video.is_relative_to(allowed_root) or not video.is_file():
            raise ValueError(f"video must exist under {allowed_root.relative_to(ROOT)}: clip {index}")
        if viewpoint == "underbody_fisheye":
            required_fisheye = ("calibration_id", "calibration_sha256", "collection_session_path",
                                "collection_session_sha256", "capture_mode", "scene_id")
            if any(not clip.get(field) for field in required_fisheye):
                raise ValueError(f"missing underbody fisheye provenance in clip {index}")
            if clip["capture_mode"] not in {"ground_static", "flight"}:
                raise ValueError(f"invalid underbody capture mode in clip {index}")
            if label == "aim_at_camera" and not clip.get("target_marker_id"):
                raise ValueError(f"camera-directed UAV event needs target_marker_id in clip {index}")
            if clip.get("object_type") is not None and not valid_object_type(clip["object_type"]):
                raise ValueError(f"invalid object_type in clip {index}")
            if label != "ordinary" and not valid_object_type(clip.get("object_type")):
                raise ValueError(f"reviewed object_type required in clip {index}")
            calibration = (ROOT / "config/calibration" / f"{clip['calibration_id']}.json").resolve()
            session = (ROOT / clip["collection_session_path"]).resolve()
            if not calibration.is_relative_to(ROOT / "config/calibration") or not calibration.is_file():
                raise ValueError(f"missing project calibration in clip {index}")
            if not session.is_relative_to(ROOT / "data/raw/own_fisheye") or not session.is_file():
                raise ValueError(f"missing project collection session in clip {index}")
            if digest(calibration) != clip["calibration_sha256"] or digest(session) != clip["collection_session_sha256"]:
                raise ValueError(f"underbody calibration or session checksum mismatch in clip {index}")
        if video not in video_metadata:
            video_metadata[video] = (digest(video), probe_duration(video))
        video_sha, duration = video_metadata[video]
        if end > duration + 0.05:
            raise ValueError(f"reviewed event extends beyond source video in clip {index}")
        if clip.get("video_sha256") and clip["video_sha256"] != video_sha:
            raise ValueError(f"source video checksum mismatch in clip {index}")
        counts[split][label] += 1
        person_splits[clip["subject_id"]].add(split)
        session_splits[clip["session_id"]].add(split)
        source_splits[video_sha].add(split)
        prepared.append((clip, video, video_sha))
    for split in SPLITS:
        if set(counts[split]) != set(LABELS):
            raise ValueError(f"all four classes required in {split}: {dict(counts[split])}")
    for name, groups in (("person", person_splits), ("session", session_splits),
                         ("source video", source_splits)):
        if any(len(values) != 1 for values in groups.values()):
            raise ValueError(f"{name} leakage across splits")
    if len(viewpoints) != 1:
        raise ValueError("fixed RGB and underbody fisheye events require separate models")
    return prepared


def extract_event(video: Path, start: float, end: float, fps: float, directory: Path) -> list[Path]:
    directory.mkdir(parents=True)
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-ss", str(start),
               "-to", str(end), "-i", str(video), "-an", "-vf", f"fps={fps:g}",
               "-q:v", "2", "-start_number", "0", str(directory / "%06d.jpg")]
    subprocess.run(command, check=True)
    frames = sorted(directory.glob("*.jpg"))
    if not frames:
        raise ValueError(f"no RGB frames extracted from {video} between {start} and {end}")
    return frames


def build(annotations: Path, output_root: Path, manifest_path: Path, fps: float) -> dict:
    if fps <= 0 or fps > 10:
        raise ValueError("sampling fps must be between 0 and 10")
    output_root = output_root.resolve()
    manifest_path = manifest_path.resolve()
    if not output_root.is_relative_to(ROOT / "data/processed"):
        raise ValueError("frame output must stay under data/processed")
    if not manifest_path.is_relative_to(ROOT / "data/annotations"):
        raise ValueError("manifest output must stay under data/annotations")
    if output_root.exists() or manifest_path.exists():
        raise FileExistsError("output already exists; never silently replace reviewed data")
    payload = json.loads(annotations.read_text())
    if payload.get("schema_version") != 1 or payload.get("task") != "camera_target_clip_annotations":
        raise ValueError("expected reviewed camera-target clip annotations")
    prepared = validate_clips(payload["clips"])
    output_root.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory(prefix=".camera-target-", dir=output_root.parent) as temporary:
        staging = Path(temporary)
        for clip, video, video_sha in prepared:
            frames = extract_event(video, float(clip["start_s"]), float(clip["end_s"]), fps,
                                   staging / clip["clip_id"])
            for frame in frames:
                final_frame = output_root / clip["clip_id"] / frame.name
                rows.append({
                    "path": str(final_frame.relative_to(ROOT)), "sha256": digest(frame),
                    "split": clip["split"], "label": clip["label"],
                    "observed_target": clip["observed_target"],
                    "clip_id": clip["clip_id"], "subject_id": clip["subject_id"],
                    "session_id": clip["session_id"], "camera_setup_id": clip["camera_setup_id"],
                    "camera_id": clip["camera_id"], "reviewer_id": clip["reviewer_id"],
                    "source_video_path": str(video.relative_to(ROOT)),
                    "source_video_sha256": video_sha,
                    "event_start_s": float(clip["start_s"]),
                    "event_end_s": float(clip["end_s"]),
                    "viewpoint_type": clip.get("viewpoint_type", "fixed_rgb"),
                })
                if clip.get("viewpoint_type") == "underbody_fisheye":
                    rows[-1].update({field: clip[field] for field in (
                        "calibration_id", "calibration_sha256", "collection_session_path",
                        "collection_session_sha256", "capture_mode", "scene_id")})
                    rows[-1]["target_marker_id"] = clip.get("target_marker_id")
                    rows[-1]["object_type"] = clip.get("object_type")
        validate_rows(rows, verify_images=False)
        staging.rename(output_root)
    audit = validate_rows(rows, verify_images=True)
    write_json(manifest_path, {"schema_version": 1, "task": "camera_target_rgb_classification",
                               "sampling_fps": fps, "annotation_sha256": digest(annotations),
                               "viewpoint_type": prepared[0][0].get("viewpoint_type", "fixed_rgb"),
                               "items": rows})
    return {"manifest": str(manifest_path), "frames": len(rows),
            "reviewed_events": len(prepared), "audit": audit}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--fps", type=float, default=2.0)
    args = parser.parse_args()
    print(json.dumps(build(args.annotations.resolve(), args.output_root, args.manifest, args.fps),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
