from __future__ import annotations

import json
import os
import struct
from pathlib import Path

from .dataset import DatasetManifest, load_dataset_manifest


ACTION_CLASSES = ("neutral", "carrying", "pointing_like", "aiming_like", "unknown")
DETECTION_CLASSES = ("person", "gun")


def jpeg_dimensions(path: str | Path) -> tuple[int, int]:
    """Read JPEG width/height without introducing an image-library dependency."""
    with Path(path).open("rb") as stream:
        if stream.read(2) != b"\xff\xd8":
            raise ValueError(f"not a JPEG file: {path}")
        while True:
            byte = stream.read(1)
            if not byte:
                break
            if byte != b"\xff":
                continue
            while byte == b"\xff":
                byte = stream.read(1)
            marker = byte[0]
            if marker in {0xD8, 0xD9} or 0xD0 <= marker <= 0xD7:
                continue
            length_bytes = stream.read(2)
            if len(length_bytes) != 2:
                break
            segment_length = struct.unpack(">H", length_bytes)[0]
            if segment_length < 2:
                raise ValueError(f"invalid JPEG segment in {path}")
            if marker in {
                0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
            }:
                payload = stream.read(segment_length - 2)
                if len(payload) < 5:
                    break
                height, width = struct.unpack(">HH", payload[1:5])
                return width, height
            stream.seek(segment_length - 2, os.SEEK_CUR)
    raise ValueError(f"JPEG dimensions not found: {path}")


def parse_yolo_boxes(
    annotation_path: str | Path, width: int, height: int
) -> tuple[tuple[int, float, float, float, float], ...]:
    boxes = []
    for line_number, line in enumerate(
        Path(annotation_path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"invalid YOLO row {annotation_path}:{line_number}")
        category = int(fields[0])
        center_x, center_y, box_width, box_height = (float(value) for value in fields[1:])
        if category not in {0, 1}:
            raise ValueError(f"unexpected YouTube-GDD category {category}")
        if not all(0.0 <= value <= 1.0 for value in (center_x, center_y, box_width, box_height)):
            raise ValueError(f"YOLO coordinates outside [0,1] at {annotation_path}:{line_number}")
        x1 = max(0.0, (center_x - box_width / 2.0) * width)
        y1 = max(0.0, (center_y - box_height / 2.0) * height)
        x2 = min(float(width), (center_x + box_width / 2.0) * width)
        y2 = min(float(height), (center_y + box_height / 2.0) * height)
        clipped_width = x2 - x1
        clipped_height = y2 - y1
        if clipped_width <= 0 or clipped_height <= 0:
            raise ValueError(f"empty YOLO box at {annotation_path}:{line_number}")
        boxes.append((category + 1, x1, y1, clipped_width, clipped_height))
    return tuple(boxes)


def write_mmdetection_coco(
    manifest: DatasetManifest, output_dir: str | Path, project_root: str | Path
) -> tuple[Path, ...]:
    output_dir = Path(output_dir).resolve()
    project_root = Path(project_root).resolve()
    if not output_dir.is_relative_to(project_root / "data"):
        raise ValueError("detector indexes must be written inside project data/")
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for split in ("train", "validation", "test"):
        images = []
        annotations = []
        annotation_id = 1
        selected = [item for item in manifest.items if item.split == split]
        for image_id, item in enumerate(selected, start=1):
            if item.annotation_path is None:
                raise ValueError(f"missing annotation path for {item.path}")
            width, height = jpeg_dimensions(item.path)
            images.append(
                {
                    "id": image_id,
                    "file_name": os.path.relpath(item.path, project_root),
                    "width": width,
                    "height": height,
                    "source_group_id": item.scene_id,
                }
            )
            for category_id, x, y, box_width, box_height in parse_yolo_boxes(
                item.annotation_path, width, height
            ):
                annotations.append(
                    {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": category_id,
                        "bbox": [x, y, box_width, box_height],
                        "area": box_width * box_height,
                        "iscrowd": 0,
                    }
                )
                annotation_id += 1
        payload = {
            "info": {
                "description": "YouTube-GDD regrouped by source video for detector pretraining",
                "version": manifest.version,
                "split": split,
            },
            "licenses": [],
            "categories": [
                {"id": 1, "name": "person", "supercategory": "person"},
                {"id": 2, "name": "gun", "supercategory": "object"},
            ],
            "images": images,
            "annotations": annotations,
        }
        output = output_dir / f"{split}.json"
        output.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
        outputs.append(output)
    return tuple(outputs)


def write_mmaction_lists(
    manifest: DatasetManifest, output_dir: str | Path, project_root: str | Path
) -> tuple[Path, ...]:
    output_dir = Path(output_dir).resolve()
    project_root = Path(project_root).resolve()
    if not output_dir.is_relative_to(project_root / "data"):
        raise ValueError("action indexes must be written inside project data/")
    output_dir.mkdir(parents=True, exist_ok=True)
    class_ids = {name: index for index, name in enumerate(ACTION_CLASSES)}
    (output_dir / "class_map.json").write_text(
        json.dumps(class_ids, indent=2) + "\n", encoding="utf-8"
    )
    outputs = []
    for split in ("train", "validation", "test"):
        lines = []
        for item in manifest.items:
            if item.split != split:
                continue
            if item.label not in class_ids:
                raise ValueError(f"unsupported action label for {item.path}: {item.label}")
            relative = os.path.relpath(item.path, project_root)
            if " " in relative:
                raise ValueError(f"MMAction list path contains spaces: {relative}")
            lines.append(f"{relative} {class_ids[item.label]}")
        output = output_dir / f"{split}.txt"
        output.write_text("\n".join(lines) + "\n", encoding="utf-8")
        outputs.append(output)
    return tuple(outputs)


def prepare_model_indexes(project_root: str | Path) -> tuple[Path, ...]:
    project_root = Path(project_root).resolve()
    data_root = project_root / "data"
    detector_manifest = load_dataset_manifest(
        data_root / "annotations/youtube_gdd/manifest.json", data_root
    )
    action_manifest = load_dataset_manifest(
        data_root / "annotations/firearm_actions_v2/manifest.json", data_root
    )
    return write_mmdetection_coco(
        detector_manifest, data_root / "processed/youtube_gdd/coco", project_root
    ) + write_mmaction_lists(
        action_manifest, data_root / "processed/firearm_actions_v2/mmaction", project_root
    )
