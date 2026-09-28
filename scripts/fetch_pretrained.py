#!/usr/bin/env python3
"""Fetch locked official pretrained weights into models/pretrained (no model execution)."""

from __future__ import annotations

import argparse
from pathlib import Path

from omni_safety.artifacts import (
    fetch_artifact,
    load_artifact_lock,
    verify_artifact,
    write_artifact_metadata,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = PROJECT_ROOT / "models/pretrained.lock.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", nargs="*", help="artifact id; default lists locked entries")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    artifacts = load_artifact_lock(LOCK_PATH, PROJECT_ROOT)
    by_id = {artifact.artifact_id: artifact for artifact in artifacts}
    if not args.artifact:
        for artifact in artifacts:
            print(f"{artifact.artifact_id}: {artifact.path} ({artifact.size_bytes} bytes)")
        return
    unknown = set(args.artifact) - set(by_id)
    if unknown:
        parser.error(f"unknown artifact ids: {sorted(unknown)}")
    for artifact_id in args.artifact:
        artifact = by_id[artifact_id]
        last_percent = -10

        def progress(done: int, total: int) -> None:
            nonlocal last_percent
            percent = int(done * 100 / total)
            if percent >= last_percent + 10 or done == total:
                print(f"{artifact_id}: {percent}%", flush=True)
                last_percent = percent

        digest = fetch_artifact(artifact, progress)
        if args.verify:
            digest = verify_artifact(artifact)
        metadata = write_artifact_metadata(artifact, digest)
        print(f"ready: {artifact.path} sha256={digest}")
        print(f"metadata: {metadata}")


if __name__ == "__main__":
    main()
