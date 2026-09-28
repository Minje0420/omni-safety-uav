from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Iterable

from .data_fetch import file_sha256, safe_extract_zip
from .dataset import REQUIRED_ACTION_LABELS, load_dataset_manifest, write_manifest
from .model_data import jpeg_dimensions, parse_yolo_boxes


FIREARM_SUBJECT_SPLITS = {
    "P1": "train",
    "P2": "train",
    "P3": "test",
    "P4": "validation",
    "P5": "train",
}


def firearm_action_label(action_code: str) -> str:
    if action_code in {"N1", "N2", "N3", "N4"}:
        return "neutral"
    if action_code in {"N5", "N6", "N7", "N10", "N11", "N12"}:
        return "carrying"
    if action_code in {"N8", "N9"}:
        return "pointing_like"
    if action_code == "PAH9":
        return "unknown"
    if action_code.startswith(("PCH", "PCW")):
        return "carrying"
    if action_code.startswith(("PAH", "PAW")):
        return "aiming_like"
    return "unknown"


def stable_group_splits(
    group_ids: Iterable[str],
    *,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
) -> dict[str, str]:
    groups = sorted(set(group_ids), key=lambda value: hashlib.sha256(value.encode()).digest())
    if not groups:
        return {}
    train_end = int(len(groups) * train_fraction)
    validation_end = train_end + int(len(groups) * validation_fraction)
    return {
        group: (
            "train" if index < train_end else "validation" if index < validation_end else "test"
        )
        for index, group in enumerate(groups)
    }


def _relative(path: Path, manifest_path: Path) -> str:
    return os.path.relpath(path.resolve(), manifest_path.parent.resolve())


def prepare_firearm_actions(data_root: str | Path) -> Path:
    data_root = Path(data_root).resolve()
    root = data_root / "raw/firearm_actions_v2/extracted/Gun_Action_Recognition_Dataset"
    manifest_path = data_root / "annotations/firearm_actions_v2/manifest.json"
    if not root.is_dir():
        raise FileNotFoundError(root)

    items: list[dict[str, object]] = []
    pattern = re.compile(
        r"^(?P<action>[^_]+)_(?P<camera>C\d+)_(?P<subject>P\d+)_(?P<variant>V\d+)_HB_(?P<take>\d+)$"
    )
    for video_path in sorted(root.glob("*/*/video.mp4")):
        video_dir = video_path.parent
        match = pattern.fullmatch(video_dir.name)
        if not match:
            raise ValueError(f"unexpected firearm-action directory name: {video_dir.name}")
        fields = match.groupdict()
        subject = fields["subject"]
        if subject not in FIREARM_SUBJECT_SPLITS:
            raise ValueError(f"unassigned participant: {subject}")
        annotation = video_dir / "label.json"
        items.append(
            {
                "path": _relative(video_path, manifest_path),
                "annotation_path": _relative(annotation, manifest_path) if annotation.is_file() else None,
                "split": FIREARM_SUBJECT_SPLITS[subject],
                "subject_id": subject,
                "scene_id": f"{subject}:{fields['camera']}",
                "label": firearm_action_label(fields["action"]),
                "attributes": {
                    "source_category": video_dir.parent.name,
                    "action_code": fields["action"],
                    "camera_id": fields["camera"],
                    "variant": fields["variant"],
                    "take": fields["take"],
                    "annotation_available": str(annotation.is_file()).lower(),
                },
                "size_bytes": video_path.stat().st_size,
                "sha256": file_sha256(video_path),
            }
        )
    payload: dict[str, object] = {
        "schema_version": 1,
        "name": "Firearm-related action recognition and object detection dataset",
        "version": "2",
        "license": "CC BY-NC 3.0",
        "source_url": "https://data.mendeley.com/datasets/bbzpxhd22j/2",
        "purpose": "temporal action pretraining and offline evaluation",
        "split_policy": "P1/P2/P5 train, P4 validation, P3 test; no participant overlap and every action label represented in each split",
        "labels": sorted(REQUIRED_ACTION_LABELS),
        "items": items,
    }
    write_manifest(manifest_path, payload, data_root)
    return manifest_path


def youtube_video_id(filename: str) -> str:
    stem = Path(filename).stem
    parts = stem.rsplit("_", 3)
    if len(parts) != 4 or not parts[0]:
        raise ValueError(f"unexpected YouTube-GDD filename: {filename}")
    return parts[0]


def sohas_source_group(stem: str) -> str:
    """Group adjacent SOHAS video frames while retaining independent stills."""

    if re.fullmatch(
        r"(?:pistol|smartphone|knife|monedero|billete|tarjeta)_\d+", stem
    ) or re.fullmatch(r"img\d+", stem):
        return f"still:{stem}"
    prefix = re.sub(r"\d+$", "", stem)
    return f"sequence:{prefix or stem}"


def prepare_firearm_verifier(data_root: str | Path) -> Path:
    """Combine firearm crops with SOHAS everyday-object hard negatives."""

    data_root = Path(data_root).resolve()
    youtube_manifest_path = data_root / "annotations/youtube_gdd/manifest.json"
    youtube = load_dataset_manifest(youtube_manifest_path, data_root)
    manifest_path = data_root / "annotations/firearm_verifier/manifest.json"
    items: list[dict[str, object]] = []

    for item in youtube.items:
        if item.annotation_path is None:
            raise ValueError(f"missing YouTube-GDD annotation for {item.path}")
        width, height = jpeg_dimensions(item.path)
        gun_index = 0
        for category_id, x, y, box_width, box_height in parse_yolo_boxes(
            item.annotation_path, width, height
        ):
            if category_id != 2:
                continue
            items.append(
                {
                    "path": _relative(item.path, manifest_path),
                    "annotation_path": _relative(item.annotation_path, manifest_path),
                    "split": item.split,
                    "subject_id": item.subject_id,
                    "scene_id": item.scene_id,
                    "label": "firearm",
                    "attributes": {
                        "bbox_xywh": f"{x:.6f},{y:.6f},{box_width:.6f},{box_height:.6f}",
                        "source_dataset": "youtube_gdd",
                        "source_class": "gun",
                        "instance_index": str(gun_index),
                    },
                    "size_bytes": item.path.stat().st_size,
                    "sha256": None,
                }
            )
            gun_index += 1

    sohas_root = (
        data_root
        / "raw/sohas/repository/Weapons and similar handled objects/"
        "Sohas_weapon-Detection-YOLOv5/obj_train_data"
    )
    if not sohas_root.is_dir():
        raise FileNotFoundError(sohas_root)
    class_names = ("pistol", "smartphone", "knife", "wallet", "bill", "card")
    image_by_split_stem = {
        (path.parent.name, path.stem): path
        for path in (sohas_root / "images").glob("*/*")
        if path.suffix.lower() in {".jpg", ".jpeg"}
    }
    label_paths = tuple((sohas_root / "labels").glob("*/*.txt"))
    split_by_group = stable_group_splits(
        sohas_source_group(path.stem) for path in label_paths
    )
    for label_path in sorted(label_paths):
        original_split = label_path.parent.name
        image_path = image_by_split_stem.get((original_split, label_path.stem))
        if image_path is None:
            raise FileNotFoundError(f"SOHAS image missing for {label_path}")
        width, height = jpeg_dimensions(image_path)
        group = sohas_source_group(label_path.stem)
        split = split_by_group[group]
        rows = [
            line
            for line in label_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for instance_index, row in enumerate(rows):
            fields = row.split()
            if len(fields) != 5:
                raise ValueError(f"invalid SOHAS label row: {label_path}")
            class_id = int(fields[0])
            if not 0 <= class_id < len(class_names):
                raise ValueError(f"invalid SOHAS class id: {label_path}")
            center_x, center_y, box_width_n, box_height_n = (
                float(value) for value in fields[1:]
            )
            if not all(
                0.0 <= value <= 1.0
                for value in (center_x, center_y, box_width_n, box_height_n)
            ):
                raise ValueError(f"SOHAS coordinates outside [0,1]: {label_path}")
            x = max(0.0, (center_x - box_width_n / 2.0) * width)
            y = max(0.0, (center_y - box_height_n / 2.0) * height)
            box_width = min(float(width) - x, box_width_n * width)
            box_height = min(float(height) - y, box_height_n * height)
            if box_width <= 0.0 or box_height <= 0.0:
                raise ValueError(f"empty SOHAS bounding box: {label_path}")
            source_class = class_names[class_id]
            items.append(
                {
                    "path": _relative(image_path, manifest_path),
                    "annotation_path": _relative(label_path, manifest_path),
                    "split": split,
                    "subject_id": f"sohas:{group}",
                    "scene_id": f"sohas:{group}",
                    "label": "firearm" if source_class == "pistol" else "lookalike",
                    "attributes": {
                        "bbox_xywh": f"{x:.6f},{y:.6f},{box_width:.6f},{box_height:.6f}",
                        "source_dataset": "sohas_weapon_lookalikes",
                        "source_class": source_class,
                        "instance_index": str(instance_index),
                        "published_split": original_split,
                    },
                    "size_bytes": image_path.stat().st_size,
                    "sha256": None,
                }
            )

    payload: dict[str, object] = {
        "schema_version": 1,
        "name": "Firearm crop verifier with handled-object hard negatives",
        "version": "youtube-gdd:99038bb+sohas:48860b9",
        "license": "Mixed: YouTube-GDD media terms and SOHAS CC BY 4.0",
        "source_url": "data/datasets.lock.json",
        "purpose": "second-stage firearm proposal verification",
        "split_policy": (
            "YouTube source-video split; SOHAS stable source-group 80/10/10 split; "
            "no scene group crosses splits"
        ),
        "labels": ["firearm", "lookalike"],
        "items": items,
    }
    write_manifest(manifest_path, payload, data_root)
    return manifest_path


def prepare_youtube_gdd(data_root: str | Path) -> Path:
    data_root = Path(data_root).resolve()
    raw_root = data_root / "raw/youtube_gdd"
    image_root = raw_root / "extracted/YouTube-GDD/images"
    repository = raw_root / "repository"
    label_archive = repository / "YouTube-GDD_test_labels.zip"
    label_root = data_root / "processed/youtube_gdd/official_labels"
    marker = label_root / ".complete.json"
    archive_hash = file_sha256(label_archive)
    if marker.is_file():
        record = json.loads(marker.read_text(encoding="utf-8"))
        if record.get("archive_sha256") != archive_hash:
            raise RuntimeError("YouTube-GDD label extraction marker mismatch")
    else:
        if label_root.exists() and any(label_root.iterdir()):
            raise RuntimeError(f"refusing to merge labels into non-empty directory: {label_root}")
        count = safe_extract_zip(label_archive, label_root)
        marker.write_text(
            json.dumps({"schema_version": 1, "archive_sha256": archive_hash, "members": count}, indent=2)
            + "\n",
            encoding="utf-8",
        )

    images = sorted(image_root.glob("*/*.jpg"))
    video_ids = [youtube_video_id(path.name) for path in images]
    split_by_video = stable_group_splits(video_ids)
    manifest_path = data_root / "annotations/youtube_gdd/manifest.json"
    items: list[dict[str, object]] = []
    for image_path, video_id in zip(images, video_ids, strict=True):
        original_split = image_path.parent.name
        annotation = label_root / "labels" / original_split / f"{image_path.stem}.txt"
        if not annotation.is_file():
            raise FileNotFoundError(annotation)
        items.append(
            {
                "path": _relative(image_path, manifest_path),
                "annotation_path": _relative(annotation, manifest_path),
                "split": split_by_video[video_id],
                "subject_id": f"source-video:{video_id}",
                "scene_id": f"source-video:{video_id}",
                "label": None,
                "attributes": {
                    "source_video_id": video_id,
                    "original_split": original_split,
                    "identity_note": "source video is a grouping proxy; person identity is unavailable",
                },
                "size_bytes": image_path.stat().st_size,
                "sha256": file_sha256(image_path),
            }
        )
    payload: dict[str, object] = {
        "schema_version": 1,
        "name": "YouTube Gun Detection Dataset",
        "version": "99038bb635db5a4a44a3326b8584bc0da08a2ba9",
        "license": "Apache-2.0 repository; source media rights remain with owners",
        "source_url": "https://github.com/UCAS-GYX/YouTube-GDD",
        "purpose": "person and object detector pretraining only",
        "split_policy": "deterministic 80/10/10 source-video groups; replaces leaky frame folds",
        "labels": ["person", "gun"],
        "items": items,
    }
    write_manifest(manifest_path, payload, data_root)
    return manifest_path
