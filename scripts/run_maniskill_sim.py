#!/usr/bin/env python3
"""Run the adaptive-perception safety loop inside a headless ManiSkill scene."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from omni_safety.closed_loop_sim import simulate_closed_loop
from omni_safety.config import load_system_config
from omni_safety.maniskill_sim import ManiSkillWorld, euclidean_distance
from omni_safety.ports import Position3D
from omni_safety.simulation_rig import load_simulation_camera_rig


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    config = load_system_config(PROJECT_ROOT / "config/system.json")
    camera_rig = load_simulation_camera_rig(
        PROJECT_ROOT / "config/simulation/maniskill_underbody_rig.json"
    )
    obstacles = (Position3D(-3.0, 1.5, 2.0),)
    with ManiSkillWorld(control_hz=config.loops.base_control_hz) as world:
        result = simulate_closed_loop(
            config,
            duration_s=30.0,
            obstacles=obstacles,
            world=world,
        )

    person_distances = [
        euclidean_distance(sample.position_enu, result.threat_position_enu)
        for sample in result.samples
    ]
    obstacle_distances = [
        euclidean_distance(sample.position_enu, obstacle)
        for sample in result.samples
        for obstacle in result.obstacles
    ]
    dispatches = {
        str(rate): sum(
            sample.detection_dispatched and sample.detection_rate_hz == rate
            for sample in result.samples
        )
        for rate in (
            config.loops.detection_normal_hz,
            config.loops.detection_candidate_hz,
            config.loops.detection_threat_hz,
        )
    }
    lower = config.planning.geofence_min_enu
    upper = config.planning.geofence_max_enu
    report = {
        "schema_version": 1,
        "simulator": result.simulator_name,
        "scenario": "static_obstacle_adaptive_perception",
        "camera_rig": {
            "rig_id": camera_rig.rig_id,
            "mount_type": camera_rig.mount_type,
            "camera_count": len(camera_rig.cameras),
            "all_boresights_point_down": all(
                camera.boresight_in_base_unit[2] < 0.0
                for camera in camera_rig.cameras
            ),
        },
        "states_seen": [state.value for state in result.states_seen],
        "final_state": result.samples[-1].state.value,
        "final_position_enu": asdict(result.samples[-1].position_enu),
        "transitions": [
            {
                "time_s": time_s,
                "previous": previous.value,
                "current": current.value,
                "reason": reason,
            }
            for time_s, previous, current, reason in result.transitions
        ],
        "adaptive_detection_dispatches": dispatches,
        "escape_maneuver": {
            "type": "seeded_random_action_chunks_in_forward_moving_escape_planes",
            "reproducible_simulation_seed": 20260915,
            "candidate_count": config.planning.escape_candidate_count,
            "chunk_commit_s": config.planning.escape_chunk_commit_s,
            "forward_step_m": config.planning.safe_distance_step_m,
            "transverse_radius_m": config.planning.escape_transverse_radius_m,
            "vertical_radius_m": config.planning.escape_vertical_radius_m,
            "terminal_velocity_mps": 0.0,
            "raw_setpoint_noise": False,
        },
        "metrics": {
            "physics_collision_count": result.physics_collision_count,
            "minimum_person_distance_m": min(person_distances),
            "minimum_obstacle_center_distance_m": min(obstacle_distances),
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
            "recovery_error_m": euclidean_distance(
                result.samples[-1].position_enu,
                result.reference_enu,
            )
            if result.reference_enu is not None
            else None,
        },
    }
    expected_states = ["NORMAL", "CAUTION", "ABORT", "RECOVERY"]
    report["passed"] = bool(
        report["states_seen"] == expected_states
        and report["final_state"] == "NORMAL"
        and report["metrics"]["physics_collision_count"] == 0
        and report["metrics"]["person_clearance_violations"] == 0
        and report["metrics"]["obstacle_clearance_violations"] == 0
        and report["metrics"]["geofence_violations"] == 0
        and all(value > 0 for value in dispatches.values())
        and report["camera_rig"]["mount_type"] == "underside"
        and report["camera_rig"]["all_boresights_point_down"]
        and report["metrics"]["recovery_error_m"]
        <= config.flight.recovery_position_tolerance_m
    )
    destination = PROJECT_ROOT / "logs/simulation/maniskill_report.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {destination.relative_to(PROJECT_ROOT)}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
