#!/usr/bin/env python3
"""Create the remote-perception HMAC key inside this project exactly once."""

from __future__ import annotations

import argparse
from pathlib import Path

from omni_safety.key_material import create_remote_shared_key


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", default="config/secrets/remote_perception.key"
    )
    args = parser.parse_args()
    path = create_remote_shared_key(PROJECT_ROOT, args.output)
    print(f"created {path.relative_to(PROJECT_ROOT)} with mode 0600")


if __name__ == "__main__":
    main()
