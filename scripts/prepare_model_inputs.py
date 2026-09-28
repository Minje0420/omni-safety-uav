#!/usr/bin/env python3
"""Convert validated manifests to existing OpenMMLab dataset formats (CPU only)."""

from pathlib import Path

from omni_safety.model_data import prepare_model_indexes


PROJECT_ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    for output in prepare_model_indexes(PROJECT_ROOT):
        print(f"ready: {output}")
