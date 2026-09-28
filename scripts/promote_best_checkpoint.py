#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from omni_safety.checkpoints import promote_best_checkpoint


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Promote the single MMEngine best checkpoint to best.pth"
    )
    parser.add_argument(
        "model", choices=("detector", "fisheye_detector", "action")
    )
    arguments = parser.parse_args()
    destination = promote_best_checkpoint(PROJECT_ROOT, arguments.model)
    print(destination.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
