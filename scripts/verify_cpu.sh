#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 -m compileall -q src scripts tests ros2_ws/src/omni_safety_ros
python3 scripts/verify_sources.py
PYTHONPATH=src python3 scripts/demo_replay.py

