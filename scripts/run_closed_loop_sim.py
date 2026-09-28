#!/usr/bin/env python3
"""Run deterministic CPU-only safety scenarios and store the report in-project."""

from __future__ import annotations

import json
from dataclasses import asdict
from math import sqrt
from pathlib import Path

from omni_safety.closed_loop_sim import simulate_closed_loop
from omni_safety.config import load_system_config
from omni_safety.ports import Position3D


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def distance(first, second):
    return sqrt(
        (first.x - second.x) ** 2
        + (first.y - second.y) ** 2
        + (first.z - second.z) ** 2
    )


def summarize(result, config):
    person_distances = [
        distance(sample.position_enu, result.threat_position_enu)
        for sample in result.samples
    ]
    obstacle_distances = [
        distance(sample.position_enu, obstacle)
        for sample in result.samples
        for obstacle in result.obstacles
    ]
    lower = config.planning.geofence_min_enu
    upper = config.planning.geofence_max_enu
    reference_distances = (
        [distance(sample.position_enu, result.reference_enu) for sample in result.samples]
        if result.reference_enu is not None
        else []
    )
    recovery_error = (
        distance(result.samples[-1].position_enu, result.reference_enu)
        if result.reference_enu is not None
        else None
    )
    return {
        "states_seen": [state.value for state in result.states_seen],
        "final_state": result.samples[-1].state.value,
        "transitions": [
            {
                "time_s": time_s,
                "previous": previous.value,
                "current": current.value,
                "reason": reason,
            }
            for time_s, previous, current, reason in result.transitions
        ],
        "final_position_enu": asdict(result.samples[-1].position_enu),
        "metrics": {
            "maximum_speed_mps": max(sample.speed_mps for sample in result.samples),
            "minimum_person_distance_m": min(person_distances),
            "minimum_obstacle_distance_m": (
                min(obstacle_distances) if obstacle_distances else None
            ),
            "person_clearance_violations": sum(
                value < config.flight.minimum_person_distance_m
                for value in person_distances
            ),
            "obstacle_clearance_violations": sum(
                value < config.flight.minimum_obstacle_distance_m
                for value in obstacle_distances
            ),
            "geofence_violations": sum(
                not (
                    lower[0] <= sample.position_enu.x <= upper[0]
                    and lower[1] <= sample.position_enu.y <= upper[1]
                    and lower[2] <= sample.position_enu.z <= upper[2]
                )
                for sample in result.samples
            ),
            "movement_while_map_unhealthy_m": sum(
                distance(previous.position_enu, current.position_enu)
                for previous, current in zip(result.samples, result.samples[1:])
                if not current.map_healthy
            ),
            "maximum_abort_displacement_m": (
                max(reference_distances) if reference_distances else None
            ),
            "safe_distance_step_achieved": (
                max(reference_distances) >= 0.9 * config.planning.safe_distance_step_m
                if reference_distances
                else None
            ),
            "recovery_reference_error_m": recovery_error,
            "recovery_success": (
                (
                    result.samples[-1].state.value == "NORMAL"
                    and recovery_error <= config.flight.recovery_position_tolerance_m
                )
                if recovery_error is not None
                else None
            ),
        },
    }


def main() -> None:
    config = load_system_config(PROJECT_ROOT / "config/system.json")
    report = {
        "schema_version": 1,
        "nominal": summarize(simulate_closed_loop(config), config),
        "map_outage": summarize(
            simulate_closed_loop(
                config, duration_s=30.0, map_outages=((1.2, 1.8),)
            ),
            config,
        ),
        "remote_dropout": summarize(
            simulate_closed_loop(
                config,
                duration_s=3.0,
                threat_active_until_s=3.0,
                remote_dropout_after_s=0.15,
            ),
            config,
        ),
        "static_obstacle": summarize(
            simulate_closed_loop(
                config,
                duration_s=30.0,
                obstacles=(Position3D(-3.0, 1.5, 2.0),),
            ),
            config,
        ),
    }
    no_spatial_violation = lambda scenario: all(
        scenario["metrics"][name] == 0
        for name in (
            "person_clearance_violations",
            "obstacle_clearance_violations",
            "geofence_violations",
        )
    )
    report["passed"] = bool(
        report["nominal"]["final_state"] == "NORMAL"
        and report["nominal"]["metrics"]["recovery_success"]
        and no_spatial_violation(report["nominal"])
        and report["map_outage"]["final_state"] == "NORMAL"
        and report["map_outage"]["metrics"]["recovery_success"]
        and no_spatial_violation(report["map_outage"])
        and report["remote_dropout"]["states_seen"] == ["NORMAL", "CAUTION"]
        and report["remote_dropout"]["metrics"]["maximum_speed_mps"] == 0.0
        and no_spatial_violation(report["remote_dropout"])
        and report["static_obstacle"]["final_state"] == "NORMAL"
        and report["static_obstacle"]["metrics"]["recovery_success"]
        and no_spatial_violation(report["static_obstacle"])
    )
    destination = PROJECT_ROOT / "logs/simulation/closed_loop_report.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {destination.relative_to(PROJECT_ROOT)}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
