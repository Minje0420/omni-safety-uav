from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


VALID_SPLITS = frozenset({"train", "validation", "test"})
REQUIRED_ACTION_LABELS = frozenset(
    {"neutral", "carrying", "pointing_like", "aiming_like", "unknown"}
)


@dataclass(frozen=True)
class DatasetItem:
    path: Path
    annotation_path: Path | None
    split: str
    subject_id: str
    scene_id: str
    label: str | None
    attributes: dict[str, str]
    sha256: str | None
    size_bytes: int | None


@dataclass(frozen=True)
class DatasetManifest:
    name: str
    version: str
    license: str
    source_url: str
    labels: frozenset[str]
    items: tuple[DatasetItem, ...]


def load_dataset_manifest(manifest_path: str | Path, data_root: str | Path) -> DatasetManifest:
    manifest_path = Path(manifest_path).resolve()
    data_root = Path(data_root).resolve()
    if not manifest_path.is_relative_to(data_root):
        raise ValueError("dataset manifest must be stored inside data root")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != 1:
        raise ValueError("unsupported dataset manifest schema")
    items = []
    for entry in raw.get("items", []):
        path = (manifest_path.parent / entry["path"]).resolve()
        if not path.is_relative_to(data_root):
            raise ValueError(f"dataset item escapes data root: {entry['path']}")
        annotation_path = None
        if entry.get("annotation_path"):
            annotation_path = (manifest_path.parent / entry["annotation_path"]).resolve()
            if not annotation_path.is_relative_to(data_root):
                raise ValueError(
                    f"dataset annotation escapes data root: {entry['annotation_path']}"
                )
        split = str(entry["split"])
        if split not in VALID_SPLITS:
            raise ValueError(f"invalid dataset split: {split}")
        subject_id = str(entry["subject_id"])
        scene_id = str(entry["scene_id"])
        if not subject_id or not scene_id:
            raise ValueError("subject_id and scene_id are required")
        items.append(
            DatasetItem(
                path=path,
                annotation_path=annotation_path,
                split=split,
                subject_id=subject_id,
                scene_id=scene_id,
                label=str(entry["label"]) if entry.get("label") is not None else None,
                attributes={str(key): str(value) for key, value in entry.get("attributes", {}).items()},
                sha256=entry.get("sha256"),
                size_bytes=entry.get("size_bytes"),
            )
        )
    return DatasetManifest(
        name=str(raw["name"]),
        version=str(raw["version"]),
        license=str(raw["license"]),
        source_url=str(raw["source_url"]),
        labels=frozenset(str(label) for label in raw.get("labels", [])),
        items=tuple(items),
    )


def validate_dataset(
    manifest: DatasetManifest,
    *,
    verify_hashes: bool = False,
    require_action_labels: bool = True,
) -> tuple[str, ...]:
    errors: list[str] = []
    if not manifest.name or not manifest.version:
        errors.append("dataset name and version are required")
    if not manifest.license or manifest.license.upper() in {"UNKNOWN", "TBD"}:
        errors.append("dataset license must be resolved before use")
    if require_action_labels:
        missing = REQUIRED_ACTION_LABELS - manifest.labels
        if missing:
            errors.append(f"missing required action labels: {sorted(missing)}")

    subject_splits: dict[str, set[str]] = {}
    scene_splits: dict[str, set[str]] = {}
    for item in manifest.items:
        subject_splits.setdefault(item.subject_id, set()).add(item.split)
        scene_splits.setdefault(item.scene_id, set()).add(item.split)
        if not item.path.is_file():
            errors.append(f"missing dataset item: {item.path}")
            continue
        if item.annotation_path is not None and not item.annotation_path.is_file():
            errors.append(f"missing dataset annotation: {item.annotation_path}")
        if item.label is not None and item.label not in manifest.labels:
            errors.append(f"item label is not declared by dataset: {item.label}")
        if item.size_bytes is not None and item.path.stat().st_size != item.size_bytes:
            errors.append(f"size mismatch: {item.path}")
        if verify_hashes:
            if not item.sha256:
                errors.append(f"missing sha256: {item.path}")
            elif file_sha256(item.path) != item.sha256.lower():
                errors.append(f"sha256 mismatch: {item.path}")

    for subject, splits in subject_splits.items():
        if len(splits) > 1:
            errors.append(f"subject leakage across splits: {subject} -> {sorted(splits)}")
    for scene, splits in scene_splits.items():
        if len(splits) > 1:
            errors.append(f"scene leakage across splits: {scene} -> {sorted(splits)}")
    return tuple(errors)


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_summary(manifest: DatasetManifest) -> dict[str, object]:
    split_counts = {split: 0 for split in sorted(VALID_SPLITS)}
    label_counts: dict[str, int] = {}
    for item in manifest.items:
        split_counts[item.split] += 1
        if item.label is not None:
            label_counts[item.label] = label_counts.get(item.label, 0) + 1
    return {
        "name": manifest.name,
        "version": manifest.version,
        "license": manifest.license,
        "items": len(manifest.items),
        "split_counts": split_counts,
        "label_counts": dict(sorted(label_counts.items())),
        "subjects": len({item.subject_id for item in manifest.items}),
        "scenes": len({item.scene_id for item in manifest.items}),
    }


def write_manifest(path: str | Path, payload: dict[str, object], data_root: str | Path) -> None:
    path = Path(path).resolve()
    data_root = Path(data_root).resolve()
    if not path.is_relative_to(data_root):
        raise ValueError("manifest output must be inside data root")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
