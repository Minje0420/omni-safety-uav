#!/usr/bin/env python3
"""Create leakage-resistant in-project indexes from downloaded public datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from omni_safety.data_prepare import (
    prepare_firearm_actions,
    prepare_firearm_verifier,
    prepare_youtube_gdd,
)
from omni_safety.dataset import dataset_summary, load_dataset_manifest, validate_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset",
        choices=("firearm_actions_v2", "youtube_gdd", "firearm_verifier", "all"),
        default="all",
        nargs="?",
    )
    args = parser.parse_args()
    selected = (
        ("firearm_actions_v2", "youtube_gdd", "firearm_verifier")
        if args.dataset == "all"
        else (args.dataset,)
    )
    for dataset_id in selected:
        if dataset_id == "firearm_actions_v2":
            path = prepare_firearm_actions(DATA_ROOT)
        elif dataset_id == "youtube_gdd":
            path = prepare_youtube_gdd(DATA_ROOT)
        else:
            path = prepare_firearm_verifier(DATA_ROOT)
        manifest = load_dataset_manifest(path, DATA_ROOT)
        errors = validate_dataset(
            manifest,
            verify_hashes=dataset_id != "firearm_verifier",
            require_action_labels=dataset_id == "firearm_actions_v2",
        )
        print(json.dumps(dataset_summary(manifest), indent=2))
        if errors:
            raise RuntimeError("\n".join(errors))
        print(f"ready: {path}")


if __name__ == "__main__":
    main()
