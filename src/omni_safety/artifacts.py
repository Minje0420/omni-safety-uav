from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class LockedArtifact:
    artifact_id: str
    framework: str
    license: str
    source_url: str
    path: Path
    size_bytes: int
    sha256: str | None


def load_artifact_lock(lock_path: str | Path, project_root: str | Path) -> tuple[LockedArtifact, ...]:
    project_root = Path(project_root).resolve()
    lock_path = (project_root / lock_path).resolve()
    if not lock_path.is_relative_to(project_root):
        raise ValueError("artifact lock escapes project root")
    raw = json.loads(lock_path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != 1:
        raise ValueError("unsupported artifact lock schema")
    model_root = (project_root / "models/pretrained").resolve()
    result = []
    seen = set()
    for entry in raw.get("artifacts", []):
        artifact_id = str(entry["id"])
        if artifact_id in seen:
            raise ValueError(f"duplicate artifact id: {artifact_id}")
        seen.add(artifact_id)
        path = (project_root / entry["path"]).resolve()
        if not path.is_relative_to(model_root):
            raise ValueError(f"pretrained artifact must stay inside models/pretrained: {path}")
        result.append(
            LockedArtifact(
                artifact_id,
                str(entry["framework"]),
                str(entry["license"]),
                str(entry["source_url"]),
                path,
                int(entry["size_bytes"]),
                str(entry["sha256"]).lower() if entry.get("sha256") else None,
            )
        )
    return tuple(result)


def artifact_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_artifact(artifact: LockedArtifact) -> str:
    if artifact.path.stat().st_size != artifact.size_bytes:
        raise RuntimeError(f"artifact size mismatch: {artifact.artifact_id}")
    actual = artifact_sha256(artifact.path)
    if artifact.sha256 and actual != artifact.sha256:
        raise RuntimeError(f"artifact SHA-256 mismatch: {artifact.artifact_id}")
    return actual


def fetch_artifact(
    artifact: LockedArtifact,
    progress: Callable[[int, int], None] | None = None,
) -> str:
    artifact.path.parent.mkdir(parents=True, exist_ok=True)
    if artifact.path.is_file():
        return verify_artifact(artifact)
    partial = artifact.path.with_name(artifact.path.name + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > artifact.size_bytes:
        raise RuntimeError(f"partial artifact exceeds locked size: {artifact.artifact_id}")
    request = urllib.request.Request(
        artifact.source_url,
        headers={
            "User-Agent": "omni-safety-artifact-fetch/1",
            **({"Range": f"bytes={offset}-"} if offset else {}),
        },
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        status = getattr(response, "status", response.getcode())
        if offset and status != 206:
            raise RuntimeError("artifact server did not honor Range resume")
        with partial.open("ab" if offset else "wb") as output:
            while True:
                chunk = response.read(4 * 1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                offset += len(chunk)
                if offset > artifact.size_bytes:
                    raise RuntimeError(f"artifact exceeded locked size: {artifact.artifact_id}")
                if progress:
                    progress(offset, artifact.size_bytes)
    if offset != artifact.size_bytes:
        raise RuntimeError(f"incomplete artifact download: {artifact.artifact_id}")
    os.replace(partial, artifact.path)
    try:
        return verify_artifact(artifact)
    except Exception:
        os.replace(artifact.path, partial)
        raise


def write_artifact_metadata(artifact: LockedArtifact, sha256: str) -> Path:
    path = artifact.path.with_suffix(artifact.path.suffix + ".json")
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "id": artifact.artifact_id,
                "framework": artifact.framework,
                "license": artifact.license,
                "source_url": artifact.source_url,
                "size_bytes": artifact.size_bytes,
                "sha256": sha256,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path
