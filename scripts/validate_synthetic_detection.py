#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from omni_safety.synthetic_validation import validate_fisheye_detection_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate derived fisheye COCO data")
    parser.add_argument("--verify-hashes", action="store_true")
    arguments = parser.parse_args()
    errors = validate_fisheye_detection_dataset(
        PROJECT_ROOT, verify_hashes=arguments.verify_hashes
    )
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        raise SystemExit(1)
    print("synthetic fisheye detection dataset is valid")


if __name__ == "__main__":
    main()
