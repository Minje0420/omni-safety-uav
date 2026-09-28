from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


MODEL_DIRECTORIES = {
    "detector": "models/trained/rtmdet_tiny_youtube_gdd",
    "fisheye_detector": "models/trained/rtmdet_tiny_youtube_gdd_fisheye_360",
    "action": "models/trained/tsm_r50_firearm_actions",
}


def promote_best_checkpoint(project_root: str | Path, model: str) -> Path:
    """Atomically copy MMEngine's single best checkpoint to stable best.pth."""

    root = Path(project_root).resolve()
    relative = MODEL_DIRECTORIES.get(model)
    if relative is None:
        raise ValueError(f"unknown model: {model}")
    directory = (root / relative).resolve()
    if not directory.is_relative_to(root / "models/trained"):
        raise ValueError("model directory escapes trained model root")
    candidates = tuple(
        path
        for path in sorted(directory.glob("best_*.pth"))
        if path.is_file() and not path.is_symlink()
    )
    if len(candidates) != 1:
        names = [path.name for path in candidates]
        raise RuntimeError(
            f"expected exactly one MMEngine best checkpoint for {model}, found {names}"
        )
    source = candidates[0]
    destination = directory / "best.pth"
    temporary = directory / "best.pth.tmp"
    with source.open("rb") as input_stream, temporary.open("xb") as output_stream:
        shutil.copyfileobj(input_stream, output_stream, length=1024 * 1024)
        output_stream.flush()
    temporary.replace(destination)
    digest = _sha256(destination)
    metadata = {
        "schema_version": 1,
        "model": model,
        "source_checkpoint": source.name,
        "size_bytes": destination.stat().st_size,
        "sha256": digest,
        "promoted_utc": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path = directory / "best.pth.json"
    metadata_temp = directory / "best.pth.json.tmp"
    metadata_temp.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    metadata_temp.replace(metadata_path)
    return destination


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
