#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from omni_safety.collection import create_collection_session


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create an in-project controlled fisheye collection session"
    )
    parser.add_argument("session_id")
    parser.add_argument("--recorded-utc", required=True, help="ISO-8601 value ending in Z")
    parser.add_argument("--calibration-id", required=True)
    parser.add_argument("--camera", action="append", required=True)
    parser.add_argument(
        "--participant",
        action="append",
        required=True,
        metavar="PARTICIPANT_ID:CONSENT_ID",
    )
    parser.add_argument("--safety-officer", required=True)
    parser.add_argument("--manual-override-operator", required=True)
    parser.add_argument("--capture-mode", choices=("ground_static", "flight"), default="ground_static")
    arguments = parser.parse_args()
    participants = {}
    for value in arguments.participant:
        participant, separator, consent = value.partition(":")
        if not separator:
            parser.error("--participant must be PARTICIPANT_ID:CONSENT_ID")
        if participant in participants:
            parser.error(f"duplicate participant: {participant}")
        participants[participant] = consent
    destination = create_collection_session(
        PROJECT_ROOT,
        session_id=arguments.session_id,
        recorded_utc=arguments.recorded_utc,
        calibration_id=arguments.calibration_id,
        cameras=tuple(arguments.camera),
        participants=participants,
        safety_officer=arguments.safety_officer,
        manual_override_operator=arguments.manual_override_operator,
        capture_mode=arguments.capture_mode,
    )
    print(destination.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
