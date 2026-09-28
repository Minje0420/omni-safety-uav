from __future__ import annotations

import hashlib
import json
from pathlib import Path


def validate_fisheye_detection_dataset(
    project_root: str | Path, *, verify_hashes: bool = False
) -> tuple[str, ...]:
    root = Path(project_root).resolve()
    dataset_root = (root / "data/derived/youtube_gdd_fisheye_360").resolve()
    if not dataset_root.is_relative_to(root / "data"):
        raise ValueError("synthetic dataset escapes project data directory")
    manifest_path = dataset_root / "generation_manifest.json"
    if not manifest_path.is_file():
        return (f"missing generation manifest: {manifest_path}",)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors = []
    if manifest.get("schema_version") != 1:
        errors.append("unsupported generation manifest schema")
    if manifest.get("azimuth_rotation_enabled") is not True:
        errors.append("360-degree azimuth rotation is not enabled")
    rows = manifest.get("items", [])
    outputs: dict[str, dict] = {}
    sources_by_split: dict[str, set[str]] = {}
    for row in rows:
        relative = str(row.get("output", ""))
        split = str(row.get("split", ""))
        output = (root / relative).resolve()
        if not output.is_relative_to(dataset_root):
            errors.append(f"synthetic output escapes dataset: {relative}")
            continue
        if relative in outputs:
            errors.append(f"duplicate synthetic output: {relative}")
        outputs[relative] = row
        if split not in {"train", "validation", "test"}:
            errors.append(f"invalid synthetic split: {split}")
        sources_by_split.setdefault(split, set()).add(str(row.get("source", "")))
        rotation = row.get("azimuth_rotation_degrees")
        band = row.get("azimuth_band_45deg")
        if not isinstance(rotation, (int, float)) or not 0.0 <= float(rotation) < 360.0:
            errors.append(f"invalid azimuth rotation: {relative}")
        if not isinstance(band, int) or not 0 <= band < 8:
            errors.append(f"invalid azimuth band: {relative}")
        if not output.is_file():
            errors.append(f"missing synthetic image: {relative}")
        elif verify_hashes and _sha256(output) != str(row.get("sha256", "")).lower():
            errors.append(f"synthetic image hash mismatch: {relative}")

    declared_counts = manifest.get("splits", {})
    for split in ("train", "validation", "test"):
        coco_path = dataset_root / "coco" / f"{split}.json"
        if not coco_path.is_file():
            errors.append(f"missing synthetic COCO split: {split}")
            continue
        coco = json.loads(coco_path.read_text(encoding="utf-8"))
        categories = [(item.get("id"), item.get("name")) for item in coco.get("categories", [])]
        if categories != [(1, "person"), (2, "gun")]:
            errors.append(f"unexpected categories in synthetic {split}")
        images = coco.get("images", [])
        annotations = coco.get("annotations", [])
        expected = declared_counts.get(split, {})
        if len(images) != expected.get("images"):
            errors.append(f"image count mismatch for synthetic {split}")
        if len(annotations) != expected.get("annotations"):
            errors.append(f"annotation count mismatch for synthetic {split}")
        image_by_id = {}
        azimuth_bands = set()
        for image in images:
            image_id = image.get("id")
            if image_id in image_by_id:
                errors.append(f"duplicate image id in synthetic {split}: {image_id}")
            image_by_id[image_id] = image
            relative = str(image.get("file_name", ""))
            if relative not in outputs or outputs[relative].get("split") != split:
                errors.append(f"COCO image absent from generation manifest: {relative}")
            rotation = image.get("azimuth_rotation_degrees")
            band = image.get("azimuth_band_45deg")
            if not isinstance(rotation, (int, float)) or not 0.0 <= float(rotation) < 360.0:
                errors.append(f"invalid COCO azimuth rotation in synthetic {split}")
            if isinstance(band, int) and 0 <= band < 8:
                azimuth_bands.add(band)
            else:
                errors.append(f"invalid COCO azimuth band in synthetic {split}")
        if azimuth_bands != set(range(8)):
            errors.append(
                f"synthetic {split} does not cover all eight 45-degree azimuth bands"
            )
        annotation_ids = set()
        for annotation in annotations:
            annotation_id = annotation.get("id")
            if annotation_id in annotation_ids:
                errors.append(f"duplicate annotation id in synthetic {split}: {annotation_id}")
            annotation_ids.add(annotation_id)
            image = image_by_id.get(annotation.get("image_id"))
            if image is None:
                errors.append(f"annotation references missing image in synthetic {split}")
                continue
            bbox = annotation.get("bbox", [])
            if len(bbox) != 4:
                errors.append(f"invalid bbox in synthetic {split}: {annotation_id}")
                continue
            x, y, width, height = (float(value) for value in bbox)
            if (
                x < 0
                or y < 0
                or width <= 0
                or height <= 0
                or x + width > image["width"] + 1e-5
                or y + height > image["height"] + 1e-5
            ):
                errors.append(f"bbox outside image in synthetic {split}: {annotation_id}")

    for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = sources_by_split.get(first, set()) & sources_by_split.get(second, set())
        if overlap:
            errors.append(f"source leakage between synthetic {first} and {second}")
    return tuple(errors)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
