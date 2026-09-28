#!/usr/bin/env python3
"""Fetch official, pinned datasets into this project without invoking model training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from omni_safety.data_fetch import (
    download_archive,
    extract_archive,
    fetch_repository,
    load_dataset_sources,
    verify_archive,
    verify_repository,
    write_provenance,
    write_repository_provenance,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = PROJECT_ROOT / "data" / "datasets.lock.json"


def human_bytes(value: int) -> str:
    amount = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if amount < 1024 or unit == "TiB":
            return f"{amount:.2f} {unit}"
        amount /= 1024
    raise AssertionError("unreachable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="*", help="dataset id; default lists the catalog")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--accept-license", action="store_true")
    args = parser.parse_args()

    sources = load_dataset_sources(LOCK_PATH, PROJECT_ROOT)
    by_id = {source.dataset_id: source for source in sources}
    if not args.dataset:
        print(
            json.dumps(
                [
                    {
                        "id": source.dataset_id,
                        "size": human_bytes(source.size_bytes),
                        "license": source.license,
                        "purpose": source.purpose,
                        "downloaded": (
                            (source.repository_path / ".git").is_dir()
                            if source.repository_only and source.repository_path is not None
                            else source.archive.is_file()
                        ),
                    }
                    for source in sources
                ],
                indent=2,
            )
        )
        return
    unknown = set(args.dataset) - set(by_id)
    if unknown:
        parser.error(f"unknown dataset ids: {sorted(unknown)}")
    if (args.download or args.extract) and not args.accept_license:
        parser.error("--accept-license is required for download or extraction")

    last_percent: dict[str, int] = {}
    for dataset_id in args.dataset:
        source = by_id[dataset_id]
        print(f"dataset: {source.name}")
        print(f"license: {source.license} ({source.license_url})")
        if source.non_commercial_only:
            print("restriction: non-commercial use unless separate permission is obtained")

        def progress(done: int, total: int) -> None:
            percent = int(done * 100 / total)
            if percent >= last_percent.get(dataset_id, -5) + 5 or done == total:
                print(
                    f"download {dataset_id}: {percent:3d}% "
                    f"({human_bytes(done)} / {human_bytes(total)})",
                    flush=True,
                )
                last_percent[dataset_id] = percent

        if args.download:
            if source.repository_only:
                fetch_repository(source)
                record = write_repository_provenance(source)
                print(f"downloaded repository: {source.repository_path}")
            else:
                actual_hash = download_archive(source, progress=progress)
                fetch_repository(source)
                record = write_provenance(source, actual_hash)
                print(f"downloaded: {source.archive}")
            print(f"provenance: {record}")
        if args.verify:
            if source.repository_only:
                print(f"commit: {verify_repository(source)}")
            else:
                print(f"sha256: {verify_archive(source)}")
        if args.extract:
            if source.repository_only:
                print("extraction: not required for repository-only source")
            else:
                extract_archive(source)
                print(f"extracted: {source.extract_to}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("interrupted; the .part file is retained for resume", file=sys.stderr)
        raise SystemExit(130)
