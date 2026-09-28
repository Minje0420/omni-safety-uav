#!/usr/bin/env python3
"""Validate and summarize the non-arming PX4 SIH to ROS 2 transport smoke test."""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ALLOWED_LOG_ROOT = (PROJECT_ROOT / "logs").resolve()


def field(text: str, name: str) -> str:
    match = re.search(rf"^{re.escape(name)}:\s*(.+)$", text, re.MULTILINE)
    if match is None:
        raise RuntimeError(f"missing field in VehicleStatus: {name}")
    return match.group(1).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", type=Path, default=Path("logs/sitl"))
    args = parser.parse_args()

    log_dir = args.log_dir.resolve()
    try:
        log_dir.relative_to(ALLOWED_LOG_ROOT)
    except ValueError as exc:
        raise RuntimeError("transport report path must remain under project logs/") from exc
    px4_text = (log_dir / "px4_sih_dds.log").read_text(encoding="utf-8")
    agent_text = (log_dir / "micro_xrce_agent.log").read_text(encoding="utf-8")
    topic_text = (log_dir / "px4_vehicle_status.txt").read_text(encoding="utf-8")
    odometry_text = (log_dir / "px4_vehicle_odometry.txt").read_text(encoding="utf-8")
    topics_text = (log_dir / "px4_ros2_topics.txt").read_text(encoding="utf-8")

    arming_state = int(field(topic_text, "arming_state"))
    nav_state = int(field(topic_text, "nav_state"))
    failsafe = field(topic_text, "failsafe") == "true"
    pose_frame = int(field(odometry_text, "pose_frame"))
    velocity_frame = int(field(odometry_text, "velocity_frame"))
    odometry_quality = int(field(odometry_text, "quality"))
    checks = {
        "px4_sih_started": "Simulation loop with 250 Hz" in px4_text,
        "xrce_client_connected": "Running, connected" in px4_text,
        "timesync_converged": "time sync converged" in px4_text,
        "agent_created_px4_entities": "datawriter created" in agent_text,
        "vehicle_status_topic_discovered": (
            "/fmu/out/vehicle_status_v1 [px4_msgs/msg/VehicleStatus]" in topics_text
        ),
        "vehicle_odometry_topic_discovered": (
            "/fmu/out/vehicle_odometry [px4_msgs/msg/VehicleOdometry]" in topics_text
        ),
        "vehicle_status_received": "timestamp:" in topic_text,
        "vehicle_odometry_received": "timestamp:" in odometry_text,
        "vehicle_odometry_is_ned": pose_frame == 1 and velocity_frame == 1,
        # PX4 EKF2 intentionally publishes quality=0 for its own odometry;
        # consumers validate frames, finite values, and covariance instead.
        "vehicle_odometry_quality_field_received": -128 <= odometry_quality <= 127,
        "vehicle_remained_disarmed": arming_state == 1,
        "vehicle_not_in_failsafe": not failsafe,
    }
    if not all(checks.values()):
        failed = ", ".join(name for name, passed in checks.items() if not passed)
        raise RuntimeError(f"PX4 transport checks failed: {failed}")

    report = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "simulation": "PX4 SIH quadrotor",
        "transport": "Micro XRCE-DDS UDP/8888",
        "ros_domain_id": 0,
        "observed_topic": "/fmu/out/vehicle_status_v1",
        "checks": checks,
        "vehicle_status": {
            "arming_state": arming_state,
            "nav_state": nav_state,
            "failsafe": failsafe,
        },
        "vehicle_odometry": {
            "pose_frame": pose_frame,
            "velocity_frame": velocity_frame,
            "quality": odometry_quality,
        },
    }
    output = log_dir / "px4_ros2_transport_report.json"
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.chmod(temporary, 0o664)
    temporary.replace(output)
    print(f"PX4 SIH -> uXRCE-DDS -> ROS 2 transport passed: {output}")


if __name__ == "__main__":
    main()
