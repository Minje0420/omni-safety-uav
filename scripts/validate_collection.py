#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from omni_safety.collection import validate_collection_session


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a controlled fisheye session")
    parser.add_argument("session_json")
    parser.add_argument("--verify-hashes", action="store_true")
    parser.add_argument(
        "--ground-only",
        action="store_true",
        help="do not require geofence/manual override verification",
    )
    arguments = parser.parse_args()
    errors = validate_collection_session(
        arguments.session_json,
        PROJECT_ROOT,
        verify_hashes=arguments.verify_hashes,
        require_flight_safety=not arguments.ground_only,
    )
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        raise SystemExit(1)
    print("collection session is valid")


if __name__ == "__main__":
    main()
