#!/usr/bin/env python3
"""Check remote model artifacts and imports without initializing CUDA or models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from omni_safety.perception_runtime_config import (
    check_perception_readiness,
    load_perception_runtime_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/perception.json")
    parser.add_argument(
        "--skip-module-check",
        action="store_true",
        help="only validate project-contained artifacts and configuration",
    )
    parser.add_argument(
        "--models-only",
        action="store_true",
        help="do not require a real rig calibration for training or 2D evaluation",
    )
    args = parser.parse_args()
    config = load_perception_runtime_config(args.config, project_root=PROJECT_ROOT)
    result = check_perception_readiness(
        config,
        check_modules=not args.skip_module_check,
        require_calibration=not args.models_only,
    )
    print(
        json.dumps(
            {
                "ready": result.ready,
                "device": config.device,
                "missing_files": result.missing_files,
                "missing_modules": result.missing_modules,
                "missing_calibrations": result.missing_calibrations,
            },
            indent=2,
        )
    )
    return 0 if result.ready else 2


if __name__ == "__main__":
    raise SystemExit(main())
