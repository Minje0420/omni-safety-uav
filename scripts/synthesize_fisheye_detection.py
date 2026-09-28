#!/usr/bin/env python3
"""Create deterministic equidistant fisheye detector ablation data.

This CPU preprocessing creates derived copies and never changes source images.
It writes only below data/synthetic/ inside this project.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from omni_safety.fisheye_synthesis import rotate_bbox_xywh, transform_bbox_xywh


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260914)
    parser.add_argument(
        "--output-root",
        default="data/derived/youtube_gdd_fisheye_360",
        help="project-relative output below data/ (default: 360-degree variant)",
    )
    parser.add_argument("--minimum-half-fov-deg", type=float, default=68.0)
    parser.add_argument("--maximum-half-fov-deg", type=float, default=84.0)
    parser.add_argument(
        "--no-azimuth-rotation",
        action="store_true",
        help="disable uniform optical-axis rotation (debug/ablation only)",
    )
    parser.add_argument(
        "--split",
        action="append",
        choices=("train", "validation", "test"),
        help="repeat to select splits; defaults to all three",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="allow replacement of an existing synthetic dataset",
    )
    arguments = parser.parse_args()
    if not 45 <= arguments.minimum_half_fov_deg <= arguments.maximum_half_fov_deg <= 88:
        parser.error("angle range must lie inside [45, 88] degrees")

    try:
        import cv2
        import numpy as np
    except ImportError as error:
        raise SystemExit("OpenCV and NumPy are required for CPU fisheye synthesis") from error

    output_root = (PROJECT_ROOT / arguments.output_root).resolve()
    if not output_root.is_relative_to((PROJECT_ROOT / "data").resolve()):
        parser.error("output root must stay inside project data/")
    if output_root.exists() and any(output_root.rglob("*")) and not arguments.force:
        raise SystemExit(
            "synthetic output already exists; inspect it or rerun explicitly with --force"
        )
    coco_root = output_root / "coco"
    coco_root.mkdir(parents=True, exist_ok=True)
    generation_rows = []
    counts = {}
    for split in arguments.split or ("train", "validation", "test"):
        images, annotations, rows = synthesize_split(
            split, arguments, output_root, cv2, np
        )
        generation_rows.extend(rows)
        counts[split] = {"images": len(images), "annotations": len(annotations)}
        source_path = PROJECT_ROOT / f"data/processed/youtube_gdd/coco/{split}.json"
        source = json.loads(source_path.read_text(encoding="utf-8"))
        coco = {
            "info": {
                "description": "Derived deterministic equidistant fisheye synthesis",
                "seed": arguments.seed,
                "split": split,
                "source": str(source_path.relative_to(PROJECT_ROOT)),
            },
            "licenses": source.get("licenses", []),
            "categories": source["categories"],
            "images": images,
            "annotations": annotations,
        }
        (coco_root / f"{split}.json").write_text(
            json.dumps(coco, separators=(",", ":")) + "\n", encoding="utf-8"
        )

    (output_root / "generation_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "seed": arguments.seed,
                "minimum_half_fov_degrees": arguments.minimum_half_fov_deg,
                "maximum_half_fov_degrees": arguments.maximum_half_fov_deg,
                "azimuth_rotation_enabled": not arguments.no_azimuth_rotation,
                "splits": counts,
                "items": generation_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(counts, indent=2))


def synthesize_split(split, arguments, output_root, cv2, np):
    source_path = PROJECT_ROOT / f"data/processed/youtube_gdd/coco/{split}.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    image_root = output_root / "images" / split
    image_root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(f"{arguments.seed}:{split}")
    annotations_by_image = {}
    for annotation in source["annotations"]:
        annotations_by_image.setdefault(annotation["image_id"], []).append(annotation)
    output_images = []
    output_annotations = []
    generation_rows = []
    annotation_id = 1
    for output_image_id, item in enumerate(source["images"], start=1):
        input_path = (PROJECT_ROOT / item["file_name"]).resolve()
        if not input_path.is_relative_to(PROJECT_ROOT / "data"):
            raise RuntimeError("source COCO image escapes project data directory")
        image = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"failed to decode {input_path}")
        height, width = image.shape[:2]
        if (width, height) != (item["width"], item["height"]):
            raise RuntimeError(f"COCO dimensions differ for {input_path}")
        half_fov = rng.uniform(
            arguments.minimum_half_fov_deg, arguments.maximum_half_fov_deg
        )
        destination_y, destination_x = np.indices((height, width), dtype=np.float32)
        center_x = (width - 1) / 2.0
        center_y = (height - 1) / 2.0
        scale = min(width, height) / 2.0
        normalized_x = (destination_x - center_x) / scale
        normalized_y = (destination_y - center_y) / scale
        radius = np.sqrt(normalized_x**2 + normalized_y**2)
        theta_max = np.deg2rad(half_fov)
        valid = radius * theta_max < (np.pi / 2.0 - 1e-5)
        source_radius = np.tan(
            np.minimum(radius * theta_max, np.pi / 2.0 - 1e-5)
        ) / np.tan(theta_max)
        factor = np.divide(
            source_radius,
            radius,
            out=np.ones_like(source_radius),
            where=radius > 1e-8,
        )
        map_x = center_x + normalized_x * factor * scale
        map_y = center_y + normalized_y * factor * scale
        map_x[~valid] = -1.0
        map_y[~valid] = -1.0
        warped = cv2.remap(
            image,
            map_x.astype(np.float32),
            map_y.astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        azimuth_rotation = (
            0.0 if arguments.no_azimuth_rotation else rng.uniform(0.0, 360.0)
        )
        if azimuth_rotation:
            rotation = cv2.getRotationMatrix2D(
                (center_x, center_y), azimuth_rotation, 1.0
            )
            warped = cv2.warpAffine(
                warped,
                rotation,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
        output_name = f"{output_image_id:06d}.jpg"
        output_path = image_root / output_name
        if not cv2.imwrite(str(output_path), warped, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise RuntimeError(f"failed to write {output_path}")
        output_images.append(
            {
                "id": output_image_id,
                "file_name": str(output_path.relative_to(PROJECT_ROOT)),
                "width": width,
                "height": height,
                "source_group_id": item.get("source_group_id"),
                "fisheye_half_fov_degrees": half_fov,
                "azimuth_rotation_degrees": azimuth_rotation,
                "azimuth_band_45deg": int(azimuth_rotation // 45.0) % 8,
            }
        )
        for annotation in annotations_by_image.get(item["id"], []):
            bbox = transform_bbox_xywh(
                annotation["bbox"],
                width=width,
                height=height,
                half_fov_degrees=half_fov,
            )
            if bbox is None:
                continue
            bbox = rotate_bbox_xywh(
                bbox,
                width=width,
                height=height,
                angle_degrees=azimuth_rotation,
            )
            if bbox is None:
                continue
            output_annotations.append(
                {
                    "id": annotation_id,
                    "image_id": output_image_id,
                    "category_id": annotation["category_id"],
                    "bbox": list(bbox),
                    "area": bbox[2] * bbox[3],
                    "iscrowd": 0,
                }
            )
            annotation_id += 1
        generation_rows.append(
            {
                "output": str(output_path.relative_to(PROJECT_ROOT)),
                "source": str(input_path.relative_to(PROJECT_ROOT)),
                "split": split,
                "half_fov_degrees": half_fov,
                "azimuth_rotation_degrees": azimuth_rotation,
                "azimuth_band_45deg": int(azimuth_rotation // 45.0) % 8,
                "sha256": sha256(output_path),
            }
        )
    return output_images, output_annotations, generation_rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
