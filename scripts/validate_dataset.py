#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from omni_safety.dataset import dataset_summary, load_dataset_manifest, validate_dataset
from omni_safety.paths import ProjectPaths


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate an in-project dataset manifest")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--hashes", action="store_true", help="verify every SHA-256")
    parser.add_argument(
        "--allow-partial-labels",
        action="store_true",
        help="allow a pretraining dataset without all project action labels",
    )
    args = parser.parse_args()
    paths = ProjectPaths(ROOT)
    manifest = load_dataset_manifest(args.manifest, paths["data_root"])
    errors = validate_dataset(
        manifest,
        verify_hashes=args.hashes,
        require_action_labels=not args.allow_partial_labels,
    )
    print(json.dumps(dataset_summary(manifest), indent=2, ensure_ascii=False))
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

