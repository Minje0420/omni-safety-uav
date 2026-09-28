from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Callable, Iterator


CHUNK_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True)
class DatasetSource:
    dataset_id: str
    name: str
    version: str
    purpose: str
    license: str
    license_url: str
    source_page: str
    archive: Path
    extract_to: Path
    size_bytes: int
    sha256: str | None
    download_url: str | None
    metadata_url: str | None
    remote_filename: str | None
    non_commercial_only: bool
    repository_url: str | None
    repository_commit: str | None
    repository_path: Path | None
    repository_only: bool = False
    repository_sparse_paths: tuple[str, ...] = ()


def _inside(root: Path, value: str | Path, description: str) -> Path:
    candidate = (root / value).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"{description} escapes project root: {value}")
    return candidate


def load_dataset_sources(lock_path: str | Path, project_root: str | Path) -> tuple[DatasetSource, ...]:
    project_root = Path(project_root).resolve()
    lock_path = _inside(project_root, lock_path, "dataset lock")
    raw = json.loads(lock_path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != 1:
        raise ValueError("unsupported dataset lock schema")

    sources: list[DatasetSource] = []
    seen: set[str] = set()
    for entry in raw.get("datasets", []):
        dataset_id = str(entry["id"])
        if dataset_id in seen:
            raise ValueError(f"duplicate dataset id: {dataset_id}")
        seen.add(dataset_id)
        archive = _inside(project_root, entry["archive"], "dataset archive")
        extract_to = _inside(project_root, entry["extract_to"], "dataset extraction")
        data_root = (project_root / "data").resolve()
        if not archive.is_relative_to(data_root) or not extract_to.is_relative_to(data_root):
            raise ValueError(f"dataset {dataset_id} must stay inside data/")
        repository_path = entry.get("repository_path")
        sources.append(
            DatasetSource(
                dataset_id=dataset_id,
                name=str(entry["name"]),
                version=str(entry["version"]),
                purpose=str(entry["purpose"]),
                license=str(entry["license"]),
                license_url=str(entry["license_url"]),
                source_page=str(entry["source_page"]),
                archive=archive,
                extract_to=extract_to,
                size_bytes=int(entry["size_bytes"]),
                sha256=str(entry["sha256"]).lower() if entry.get("sha256") else None,
                download_url=entry.get("download_url"),
                metadata_url=entry.get("metadata_url"),
                remote_filename=entry.get("remote_filename"),
                non_commercial_only=bool(entry.get("non_commercial_only", False)),
                repository_url=entry.get("repository_url"),
                repository_commit=entry.get("repository_commit"),
                repository_path=(
                    _inside(project_root, repository_path, "dataset repository")
                    if repository_path
                    else None
                ),
                repository_only=bool(entry.get("repository_only", False)),
                repository_sparse_paths=tuple(
                    str(value) for value in entry.get("repository_sparse_paths", [])
                ),
            )
        )
    return tuple(sources)


def resolve_download_url(source: DatasetSource, opener: Callable[..., object] = urllib.request.urlopen) -> str:
    if source.download_url:
        return source.download_url
    if not source.metadata_url or not source.remote_filename:
        raise ValueError(f"dataset {source.dataset_id} has no download locator")
    request = urllib.request.Request(
        source.metadata_url,
        headers={
            "Accept": "application/vnd.mendeley-public-dataset.1+json",
            "User-Agent": "omni-safety-dataset-fetch/1",
        },
    )
    with opener(request, timeout=60) as response:  # type: ignore[call-arg]
        entries = json.load(response)
    matches = [entry for entry in entries if entry.get("filename") == source.remote_filename]
    if len(matches) != 1:
        raise RuntimeError(
            f"expected one {source.remote_filename!r} entry, received {len(matches)}"
        )
    details = matches[0].get("content_details", {})
    if int(details.get("size", -1)) != source.size_bytes:
        raise RuntimeError(f"upstream size changed for {source.dataset_id}")
    upstream_hash = details.get("sha256_hash")
    if source.sha256 and str(upstream_hash).lower() != source.sha256:
        raise RuntimeError(f"upstream SHA-256 changed for {source.dataset_id}")
    return str(details["download_url"])


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_archive(source: DatasetSource) -> str:
    if not source.archive.is_file():
        raise FileNotFoundError(source.archive)
    actual_size = source.archive.stat().st_size
    if actual_size != source.size_bytes:
        raise RuntimeError(
            f"size mismatch for {source.dataset_id}: {actual_size} != {source.size_bytes}"
        )
    actual_hash = file_sha256(source.archive)
    if source.sha256 and actual_hash != source.sha256:
        raise RuntimeError(f"SHA-256 mismatch for {source.dataset_id}")
    return actual_hash


def download_archive(
    source: DatasetSource,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> str:
    source.archive.parent.mkdir(parents=True, exist_ok=True)
    partial = source.archive.with_name(source.archive.name + ".part")
    if source.archive.exists():
        return verify_archive(source)
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > source.size_bytes:
        raise RuntimeError(f"partial download is larger than expected: {partial}")

    url = resolve_download_url(source)
    while offset < source.size_bytes:
        headers = {"User-Agent": "omni-safety-dataset-fetch/1"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(url, headers=headers)
        try:
            response = urllib.request.urlopen(request, timeout=120)
        except urllib.error.HTTPError as error:
            if error.code == 416 and offset == source.size_bytes:
                break
            raise
        with response:
            status = getattr(response, "status", response.getcode())
            if offset and status != 206:
                raise RuntimeError("server did not honor resumed download Range request")
            mode = "ab" if offset else "wb"
            with partial.open(mode) as output:
                while True:
                    chunk = response.read(CHUNK_BYTES)
                    if not chunk:
                        break
                    output.write(chunk)
                    offset += len(chunk)
                    if offset > source.size_bytes:
                        raise RuntimeError(f"download exceeded locked size for {source.dataset_id}")
                    if progress:
                        progress(offset, source.size_bytes)
        if offset < source.size_bytes:
            # A clean but early EOF can occur at proxies. Re-resolve expiring URLs and resume.
            url = resolve_download_url(source)

    if partial.stat().st_size != source.size_bytes:
        raise RuntimeError(f"incomplete download for {source.dataset_id}")
    os.replace(partial, source.archive)
    try:
        return verify_archive(source)
    except Exception:
        os.replace(source.archive, partial)
        raise


def _safe_zip_members(archive: zipfile.ZipFile, destination: Path) -> Iterator[zipfile.ZipInfo]:
    root = destination.resolve()
    for member in archive.infolist():
        pure = PurePosixPath(member.filename)
        if pure.is_absolute() or ".." in pure.parts:
            raise RuntimeError(f"unsafe ZIP member path: {member.filename}")
        target = (root / Path(*pure.parts)).resolve()
        if not target.is_relative_to(root):
            raise RuntimeError(f"ZIP member escapes extraction root: {member.filename}")
        unix_mode = (member.external_attr >> 16) & 0o170000
        if unix_mode == 0o120000:
            raise RuntimeError(f"ZIP symlink is not allowed: {member.filename}")
        yield member


def safe_extract_zip(archive_path: str | Path, destination: str | Path) -> int:
    """Extract a ZIP only after validating every member path and link type."""
    archive_path = Path(archive_path).resolve()
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        members = tuple(_safe_zip_members(archive, destination))
        archive.extractall(destination, members=members)
    return len(members)


def extract_archive(source: DatasetSource) -> None:
    verify_archive(source)
    marker = source.extract_to / ".complete.json"
    if marker.is_file():
        record = json.loads(marker.read_text(encoding="utf-8"))
        if record.get("archive_sha256") == file_sha256(source.archive):
            return
        raise RuntimeError(f"extraction marker does not match archive for {source.dataset_id}")
    if source.extract_to.exists() and any(source.extract_to.iterdir()):
        raise RuntimeError(f"refusing to merge into non-empty directory: {source.extract_to}")
    source.extract_to.mkdir(parents=True, exist_ok=True)
    member_count = safe_extract_zip(source.archive, source.extract_to)
    marker.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_id": source.dataset_id,
                "archive_sha256": file_sha256(source.archive),
                "member_count": member_count,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def fetch_repository(source: DatasetSource) -> None:
    if not source.repository_url:
        return
    if not source.repository_commit or source.repository_path is None:
        raise ValueError(f"incomplete repository lock for {source.dataset_id}")
    destination = source.repository_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not (destination / ".git").is_dir():
        raise RuntimeError(f"refusing to overwrite non-git dataset path: {destination}")
    if not destination.exists():
        subprocess.run(
            ["git", "clone", "--filter=blob:none", "--no-checkout", source.repository_url, str(destination)],
            check=True,
        )
    if source.repository_sparse_paths:
        for sparse_path in source.repository_sparse_paths:
            pure = PurePosixPath(sparse_path)
            if pure.is_absolute() or ".." in pure.parts:
                raise ValueError(
                    f"unsafe sparse repository path for {source.dataset_id}: {sparse_path}"
                )
        subprocess.run(
            ["git", "sparse-checkout", "init", "--cone"],
            cwd=destination,
            check=True,
        )
        subprocess.run(
            ["git", "sparse-checkout", "set", *source.repository_sparse_paths],
            cwd=destination,
            check=True,
        )
    origin = subprocess.check_output(
        ["git", "remote", "get-url", "origin"], cwd=destination, text=True
    ).strip()
    if origin != source.repository_url:
        raise RuntimeError(f"dataset repository origin mismatch: {destination}")
    subprocess.run(
        ["git", "fetch", "--depth=1", "origin", source.repository_commit],
        cwd=destination,
        check=True,
    )
    subprocess.run(
        ["git", "checkout", "--detach", source.repository_commit],
        cwd=destination,
        check=True,
    )
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=destination, text=True).strip()
    if actual != source.repository_commit:
        raise RuntimeError(f"dataset repository commit mismatch for {source.dataset_id}")


def verify_repository(source: DatasetSource) -> str:
    if not source.repository_url or not source.repository_commit or source.repository_path is None:
        raise ValueError(f"incomplete repository lock for {source.dataset_id}")
    if not (source.repository_path / ".git").is_dir():
        raise FileNotFoundError(source.repository_path)
    origin = subprocess.check_output(
        ["git", "remote", "get-url", "origin"], cwd=source.repository_path, text=True
    ).strip()
    if origin != source.repository_url:
        raise RuntimeError(f"dataset repository origin mismatch: {source.repository_path}")
    actual = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=source.repository_path, text=True
    ).strip()
    if actual != source.repository_commit:
        raise RuntimeError(f"dataset repository commit mismatch for {source.dataset_id}")
    for sparse_path in source.repository_sparse_paths:
        if not (source.repository_path / sparse_path).exists():
            raise RuntimeError(
                f"sparse dataset path is missing for {source.dataset_id}: {sparse_path}"
            )
    return actual


def write_provenance(source: DatasetSource, actual_sha256: str) -> Path:
    record_path = source.archive.parent / "source_manifest.json"
    payload = {
        "schema_version": 1,
        "dataset_id": source.dataset_id,
        "name": source.name,
        "version": source.version,
        "purpose": source.purpose,
        "license": source.license,
        "license_url": source.license_url,
        "source_page": source.source_page,
        "archive": source.archive.name,
        "size_bytes": source.size_bytes,
        "sha256": actual_sha256,
        "non_commercial_only": source.non_commercial_only,
        "redistribution_review_required": True,
    }
    record_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return record_path


def write_repository_provenance(source: DatasetSource) -> Path:
    commit = verify_repository(source)
    assert source.repository_path is not None
    record_path = source.repository_path.parent / "source_manifest.json"
    payload = {
        "schema_version": 1,
        "dataset_id": source.dataset_id,
        "name": source.name,
        "version": source.version,
        "purpose": source.purpose,
        "license": source.license,
        "license_url": source.license_url,
        "source_page": source.source_page,
        "repository_url": source.repository_url,
        "repository_commit": commit,
        "repository_sparse_paths": list(source.repository_sparse_paths),
        "non_commercial_only": source.non_commercial_only,
        "redistribution_review_required": True,
    }
    record_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return record_path
