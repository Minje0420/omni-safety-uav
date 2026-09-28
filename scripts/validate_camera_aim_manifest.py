#!/usr/bin/env python3
"""Validate frame-level camera-aim labels and leakage boundaries before training."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "validation", "test")
LABELS = ("ordinary", "firearm_carrying", "aim_elsewhere", "aim_at_camera")
TARGETS = {
    "ordinary": "no_firearm",
    "firearm_carrying": "carried_not_aimed",
    "aim_elsewhere": "away_from_camera_marker",
    "aim_at_camera": "camera_marker",
}
OBJECT_TYPE = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")


def valid_object_type(value: object) -> bool:
    return isinstance(value, str) and OBJECT_TYPE.fullmatch(value) is not None


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def validate_rows(rows: list[dict], *, verify_images: bool = True) -> dict:
    if not rows:
        raise ValueError("no independently labeled camera-target RGB frames")
    required = ("path", "sha256", "split", "label", "clip_id", "subject_id",
                "session_id", "camera_setup_id", "camera_id", "observed_target", "reviewer_id")
    group_splits = defaultdict(set)
    subject_splits = defaultdict(set)
    session_splits = defaultdict(set)
    scene_splits = defaultdict(set)
    hash_splits = defaultdict(set)
    hash_clips = defaultdict(set)
    source_video_splits = defaultdict(set)
    clip_labels = defaultdict(set)
    clip_metadata = defaultdict(lambda: defaultdict(set))
    counts = {split: Counter() for split in SPLITS}
    clip_sets = {split: defaultdict(set) for split in SPLITS}
    camera_setups = {split: set() for split in SPLITS}
    verified_source_videos = {}
    verified_provenance = {}
    viewpoints = set()
    capture_modes = {split: set() for split in SPLITS}
    object_types = {split: defaultdict(set) for split in SPLITS}
    object_type_labels = {split: defaultdict(lambda: defaultdict(set)) for split in SPLITS}
    for index, row in enumerate(rows):
        if any(not row.get(key) for key in required):
            raise ValueError(f"missing required camera-target annotation in row {index}")
        split, label = row["split"], row["label"]
        if split not in SPLITS or label not in LABELS:
            raise ValueError(f"unsupported split or target label in row {index}")
        viewpoint = row.get("viewpoint_type", "fixed_rgb")
        if viewpoint not in {"fixed_rgb", "underbody_fisheye"}:
            raise ValueError(f"unsupported viewpoint in row {index}")
        viewpoints.add(viewpoint)
        if row["observed_target"] != TARGETS[label]:
            raise ValueError(f"label and independently reviewed target disagree in row {index}")
        if row.get("object_type") is not None and not valid_object_type(row["object_type"]):
            raise ValueError(f"invalid object_type in row {index}")
        image = (ROOT / row["path"]).resolve()
        if not image.is_relative_to(ROOT / "data"):
            raise ValueError(f"camera-target data path escapes data/: row {index}")
        if verify_images:
            if digest(image) != row["sha256"]:
                raise ValueError(f"image checksum mismatch in row {index}")
            with Image.open(image) as source:
                checked = ImageOps.exif_transpose(source)
                if checked.mode not in ("RGB", "RGBA") or min(checked.size) < 64:
                    raise ValueError(f"not a usable RGB image in row {index}")
        if bool(row.get("source_video_path")) != bool(row.get("source_video_sha256")):
            raise ValueError(f"incomplete source video provenance in row {index}")
        if viewpoint == "underbody_fisheye":
            required_fisheye = ("calibration_id", "calibration_sha256", "collection_session_path",
                                "collection_session_sha256", "capture_mode", "scene_id")
            if any(not row.get(field) for field in required_fisheye) or not row.get("source_video_path"):
                raise ValueError(f"missing underbody fisheye provenance in row {index}")
            if row["capture_mode"] not in {"ground_static", "flight"}:
                raise ValueError(f"invalid underbody capture mode in row {index}")
            if label == "aim_at_camera" and not row.get("target_marker_id"):
                raise ValueError(f"camera-directed UAV event needs target_marker_id in row {index}")
            if label != "ordinary" and not valid_object_type(row.get("object_type")):
                raise ValueError(f"reviewed object_type required in row {index}")
            calibration = (ROOT / "config/calibration" / f"{row['calibration_id']}.json").resolve()
            session = (ROOT / row["collection_session_path"]).resolve()
            for name, path, allowed, expected in (
                ("calibration", calibration, ROOT / "config/calibration", row["calibration_sha256"]),
                ("collection session", session, ROOT / "data/raw/own_fisheye", row["collection_session_sha256"]),
            ):
                if not path.is_relative_to(allowed):
                    raise ValueError(f"underbody {name} path escapes registry in row {index}")
                if verify_images:
                    if path not in verified_provenance:
                        verified_provenance[path] = digest(path)
                    if verified_provenance[path] != expected:
                        raise ValueError(f"underbody {name} checksum mismatch in row {index}")
            capture_modes[split].add(row["capture_mode"])
        if row.get("source_video_path"):
            source_video = (ROOT / row["source_video_path"]).resolve()
            allowed_raw = ROOT / ("data/raw/own_fisheye" if viewpoint == "underbody_fisheye"
                                  else "data/raw/camera_target")
            if not source_video.is_relative_to(allowed_raw):
                raise ValueError(f"source video path escapes camera-target raw data in row {index}")
            if verify_images:
                if source_video not in verified_source_videos:
                    verified_source_videos[source_video] = digest(source_video)
                if verified_source_videos[source_video] != row["source_video_sha256"]:
                    raise ValueError(f"source video checksum mismatch in row {index}")
        group_splits[row["clip_id"]].add(split)
        subject_splits[row["subject_id"]].add(split)
        session_splits[row["session_id"]].add(split)
        if viewpoint == "underbody_fisheye":
            scene_splits[row["scene_id"]].add(split)
        hash_splits[row["sha256"]].add(split)
        hash_clips[row["sha256"]].add(row["clip_id"])
        if row.get("source_video_sha256"):
            source_video_splits[row["source_video_sha256"]].add(split)
        clip_labels[row["clip_id"]].add(label)
        for field in ("subject_id", "session_id", "camera_setup_id", "camera_id",
                      "source_video_path", "source_video_sha256", "viewpoint_type",
                      "calibration_id", "calibration_sha256", "collection_session_path",
                      "collection_session_sha256", "capture_mode", "target_marker_id", "scene_id",
                      "object_type"):
            clip_metadata[row["clip_id"]][field].add(row.get(field))
        counts[split][label] += 1
        clip_sets[split][label].add(row["clip_id"])
        if viewpoint == "underbody_fisheye" and row.get("object_type"):
            object_types[split][row["object_type"]].add(row["clip_id"])
            object_type_labels[split][row["object_type"]][label].add(row["clip_id"])
        camera_setups[split].add(row["camera_setup_id"])
    for category, collection in (("clip", group_splits), ("person", subject_splits),
                                 ("session", session_splits), ("scene", scene_splits),
                                 ("image hash", hash_splits),
                                 ("source video", source_video_splits)):
        bad = [key for key, values in collection.items() if len(values) != 1]
        if bad:
            raise ValueError(f"{category} leakage across splits: {bad[:5]}")
    bad_clips = [name for name, values in clip_labels.items() if len(values) != 1]
    if bad_clips:
        raise ValueError(f"clip contains multiple event labels: {bad_clips[:5]}")
    inconsistent_clips = [name for name, fields in clip_metadata.items()
                          if any(len(values) != 1 for values in fields.values())]
    if inconsistent_clips:
        raise ValueError(f"clip metadata changes within event: {inconsistent_clips[:5]}")
    reused_images = [name for name, values in hash_clips.items() if len(values) != 1]
    if reused_images:
        raise ValueError(f"same image appears in multiple clips: {reused_images[:5]}")
    if len(viewpoints) != 1:
        raise ValueError("fixed RGB and underbody fisheye events require separate models")
    for split in SPLITS:
        if set(counts[split]) != set(LABELS):
            raise ValueError(f"missing class in {split}: {dict(counts[split])}")
    return {
        "status": "passed", "scope": "annotation and split integrity, not classifier performance",
        "image_count": len(rows),
        "frames_by_split": {name: dict(counts[name]) for name in SPLITS},
        "independent_clips_by_split": {name: {label: len(clip_sets[name][label]) for label in LABELS}
                                       for name in SPLITS},
        "persons_by_split": {name: sum(1 for values in subject_splits.values() if name in values)
                             for name in SPLITS},
        "scenes_by_split": {name: sum(1 for values in scene_splits.values() if name in values)
                            for name in SPLITS},
        "camera_setups_by_split": {name: sorted(camera_setups[name]) for name in SPLITS},
        "viewpoint_type": next(iter(viewpoints)),
        "capture_modes_by_split": {name: sorted(capture_modes[name]) for name in SPLITS},
        "independent_events_by_object_type": {
            name: {kind: len(events) for kind, events in sorted(object_types[name].items())}
            for name in SPLITS},
        "independent_events_by_object_type_and_label": {
            name: {kind: {label: len(events) for label, events in sorted(classes.items())}
                   for kind, classes in sorted(object_type_labels[name].items())}
            for name in SPLITS},
        "warning": "Frame totals from the same clip are correlated; camera-aim recall must be evaluated on independent clips and a held-out setting.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.manifest.read_text())
    if payload.get("schema_version") != 1 or payload.get("task") != "camera_target_rgb_classification":
        raise ValueError("unexpected camera-target manifest schema")
    print(json.dumps(validate_rows(payload["items"]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
