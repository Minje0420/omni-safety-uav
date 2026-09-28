#!/usr/bin/env python3
"""Report whether an active vehicle profile has enough latency clearance."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from omni_safety.config import load_system_config
from omni_safety.latency_safety import estimate_latency_safety_envelope


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--speed-mps",
        type=float,
        help="speed to evaluate; defaults to the active profile maximum",
    )
    arguments = parser.parse_args()
    config = load_system_config(PROJECT_ROOT / "config/system.json")
    speed = (
        config.vehicle.maximum_speed_mps
        if arguments.speed_mps is None
        else arguments.speed_mps
    )
    envelope = estimate_latency_safety_envelope(
        vehicle=config.vehicle,
        mapping=config.mapping,
        flight=config.flight,
        planning=config.planning,
        current_speed_mps=speed,
    )
    report = {
        "vehicle_profile": config.vehicle.profile_id,
        "flight_test_calibrated": config.vehicle.flight_test_calibrated,
        "evaluated_speed_mps": speed,
        "latency_percentile": config.mapping.latency_percentile,
        **asdict(envelope),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
