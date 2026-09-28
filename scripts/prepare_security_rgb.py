#!/usr/bin/env python3
"""Prepare person-disjoint RGB action images with everyday-object negatives."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from security_rgb import CLASSES, SUBJECT_SPLITS, action_class

ROOT = Path(__file__).resolve().parents[1]
ACTION_MANIFEST = ROOT / "data/annotations/firearm_actions_v2/manifest.json"
OBJECT_MANIFEST = ROOT / "data/annotations/firearm_verifier/manifest.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT))


def extract_video(item: dict, output: Path, count: int) -> list[dict]:
    attributes = item["attributes"]
    code = attributes["action_code"]
    label = action_class(code)
    subject = attributes["variant"]
    split = SUBJECT_SPLITS[subject]
    path = (ACTION_MANIFEST.parent / item["path"]).resolve()
    annotation_path = path.parent / "label.json"
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot decode {path}")
    try:
        n_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        annotations = json.loads(annotation_path.read_text()) if annotation_path.is_file() else {}
        boxes = defaultdict(list)
        for annotation in annotations.get("annotations", []):
            boxes[int(annotation["image_id"]) - 1].append(annotation["bbox"])
        # Only use firearm frames with a visible annotated object. Sequence labels
        # remain weak frame labels; actual human intent is not annotated.
        available = sorted(i for i in boxes if 0 <= i < n_frames) if label != "ordinary" else list(range(n_frames))
        if not available:
            return []
        positions = np.linspace(int(0.2 * (len(available) - 1)), int(0.8 * (len(available) - 1)), count).round().astype(int)
        selected = {available[int(i)] for i in positions}
        records = []
        for frame_index in range(max(selected) + 1):
            if not capture.grab():
                raise RuntimeError(f"video ended before frame {frame_index}: {path}")
            if frame_index not in selected:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                raise RuntimeError(f"failed frame {frame_index}: {path}")
            height, width = frame.shape[:2]
            scale = min(1.0, 640.0 / max(height, width))
            resized = cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
            image_path = output / "images" / path.parent.name / f"{frame_index:06d}.jpg"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(image_path), resized, [cv2.IMWRITE_JPEG_QUALITY, 93]):
                raise OSError(f"cannot write {image_path}")
            records.append({
                "path": relative(image_path), "label": label or "unmodeled_firearm_action",
                "split": split if label is not None else "challenge",
                "source": "firearm_actions_v2", "group": path.parent.name,
                "subject": subject, "camera": attributes["camera_id"],
                "location": item["subject_id"], "action_code": code,
                "source_video": relative(path), "frame_index_zero_based": frame_index,
                "sha256": sha256(image_path),
                "source_width": width, "source_height": height,
                "gun_boxes_source_xywh": boxes.get(frame_index, []),
            })
        return records
    finally:
        capture.release()


def object_negatives() -> list[dict]:
    payload = json.loads(OBJECT_MANIFEST.read_text())
    by_image = defaultdict(list)
    for item in payload["items"]:
        if item["attributes"]["source_dataset"] == "sohas_weapon_lookalikes":
            by_image[item["path"]].append(item)
    records = []
    for image, items in sorted(by_image.items()):
        classes = {x["attributes"]["source_class"] for x in items}
        # A knife is not an everyday-safe example. Exclude mixed firearm images.
        if not classes or not classes.issubset({"smartphone", "wallet", "bill", "card"}):
            continue
        item = items[0]
        if len({x["split"] for x in items}) != 1:
            raise ValueError(f"image crosses existing groups: {image}")
        path = (OBJECT_MANIFEST.parent / image).resolve()
        records.append({
            "path": relative(path), "label": "ordinary", "split": item["split"],
            "source": "sohas_everyday", "group": item["scene_id"],
            "subject": None, "camera": "unspecified", "location": "unspecified",
            "action_code": "+".join(sorted(classes)), "sha256": sha256(path),
        })
    return records


def validate_records(records: list[dict]) -> dict:
    group_splits = defaultdict(set)
    subject_splits = defaultdict(set)
    hash_splits = defaultdict(set)
    for row in records:
        if row["split"] == "challenge":
            continue
        group_splits[(row["source"], row["group"])].add(row["split"])
        hash_splits[row["sha256"]].add(row["split"])
        if row["source"] == "firearm_actions_v2":
            subject_splits[row["subject"]].add(row["split"])
        if row["label"] not in CLASSES:
            raise ValueError(f"undeclared label: {row['label']}")
    for name, groups in (("source group", group_splits), ("person", subject_splits), ("image hash", hash_splits)):
        overlaps = {str(k): sorted(v) for k, v in groups.items() if len(v) > 1}
        if overlaps:
            raise ValueError(f"{name} leakage: {overlaps}")
    counts = {}
    for split in ("train", "validation", "test"):
        rows = [row for row in records if row["split"] == split]
        classes = Counter(row["label"] for row in rows)
        if set(classes) != set(CLASSES):
            raise ValueError(f"missing class in {split}: {classes}")
        counts[split] = {
            "images": len(rows), "classes": dict(classes),
            "sources": dict(Counter(row["source"] for row in rows)),
            "action_videos": len({row["group"] for row in rows if row["source"] == "firearm_actions_v2"}),
        }
    return {"split_counts": counts, "subject_splits": {k: sorted(v) for k, v in subject_splits.items()}, "leakage_checks_passed": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/security_rgb_v1")
    parser.add_argument("--frames-per-video", type=int, default=12)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not output.is_relative_to(ROOT / "data/processed"):
        parser.error("output must be inside data/processed")
    if (output / "manifest.json").exists():
        raise FileExistsError("manifest already exists; choose a new output directory")
    if args.frames_per_video < 1 or args.workers < 1:
        parser.error("frame count and workers must be positive")
    cv2.setNumThreads(1)
    videos = json.loads(ACTION_MANIFEST.read_text())["items"]
    records = []
    excluded_videos = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for index, result in enumerate(executor.map(lambda item: extract_video(item, output, args.frames_per_video), videos), 1):
            if not result:
                excluded_videos.append({"video": videos[index - 1]["path"], "reason": "No valid visible-object annotation frames (or empty video); no inferred firearm label used."})
            records.extend(result)
            if index % 50 == 0:
                print(f"prepared_videos={index}/{len(videos)}", flush=True)
    records.extend(object_negatives())
    # Remove exact duplicates, quarantining *all* copies if split or label differs.
    by_hash = defaultdict(list)
    for row in records:
        by_hash[row["sha256"]].append(row)
    clean, quarantined, duplicates = [], 0, 0
    for rows in by_hash.values():
        if len({(row["split"], row["label"]) for row in rows}) > 1:
            quarantined += len(rows)
        else:
            clean.append(rows[0])
            duplicates += len(rows) - 1
    audit = validate_records(clean)
    payload = {
        "schema_version": 1, "classes": list(CLASSES), "items": clean,
        "task": "single_RGB_security_image_classification",
        "label_semantics": "Visible behavior, not civilian/military identity or intent; ordinary means no labeled firearm, not absence of all hazards.",
        "split_policy": "Action dataset: V1 train, V3 validation, V2/V4 test. P is camera position, V is performer. SOHAS source groups are separate; identities unavailable.",
        "validation_limitation": "V3 has no handgun clips; firearm validation positives are long guns. Test V2 includes handguns, V4 adds an independent long-gun performer.",
        "frame_label_limitation": "Clip action labels transferred to central RGB frames; visible annotated firearms required for armed clips. No per-frame intent labels.",
        "frames_per_video": args.frames_per_video,
        "excluded_videos": excluded_videos,
        "duplicate_images_removed": duplicates, "cross_split_or_label_duplicates_quarantined": quarantined,
        "excluded_from_training": "PAH9 reload is kept in challenge split; knives and mixed SOHAS images are not ordinary negatives.",
        "licenses": {
            "firearm_actions_v2": {"license": "CC BY-NC 3.0", "source": "https://data.mendeley.com/datasets/bbzpxhd22j/2", "commercial_permission_required": True},
            "sohas": {"license_file": "CC BY 4.0", "readme_license": "CC BY-SA 4.0", "note": "Upstream notices disagree; retain both and attribution; this local experiment does not redistribute data.", "source": "https://github.com/ari-dasci/OD-WeaponDetection/tree/48860b990e4d4f57fe100248887fceb248475dc8"},
        },
        "source_manifest_sha256": {"actions": sha256(ACTION_MANIFEST), "objects": sha256(OBJECT_MANIFEST)},
        **audit,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "manifest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
    print(f"manifest={output / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
