#!/usr/bin/env python3
"""Inject a deterministic ROS 2 scenario and verify the onboard safety chain."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from pathlib import Path

import rclpy
from nav_msgs.msg import Odometry
from omni_safety_interfaces.msg import SafetyState, ThreatObservation, ThreatObservationArray
from omni_safety_interfaces.msg import ValidatedSetpoint
from px4_msgs.msg import TrajectorySetpoint, VehicleOdometry, VehicleStatus
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Bool, Header


class ClosedLoopProbe(Node):
    def __init__(self, *, external_px4: bool = False) -> None:
        super().__init__("omni_closed_loop_probe")
        self.external_px4 = external_px4
        sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        px4_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        state_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        self._odometry = self.create_publisher(
            Odometry, "/omni/navigation/odometry", sensor_qos
        )
        self._map = self.create_publisher(
            point_cloud2.PointCloud2, "/omni/navigation/map", sensor_qos
        )
        self._threats = self.create_publisher(
            ThreatObservationArray, "/omni/perception/threats", sensor_qos
        )
        self._vehicle_status = self.create_publisher(
            VehicleStatus, "/fmu/out/vehicle_status_v1", px4_qos
        )
        self._vehicle_odometry = self.create_publisher(
            VehicleOdometry, "/fmu/out/vehicle_odometry", px4_qos
        )
        self._mission_setpoint = self.create_publisher(
            ValidatedSetpoint, "/omni/mission/validated_setpoint", px4_qos
        )
        self.create_subscription(
            SafetyState, "/omni/safety/state", self._on_state, state_qos
        )
        self.create_subscription(
            Bool, "/omni/planner/ready", self._on_planner_ready, sensor_qos
        )
        self.create_subscription(
            ValidatedSetpoint,
            "/omni/planner/validated_setpoint",
            self._on_safety_setpoint,
            sensor_qos,
        )
        self.create_subscription(
            TrajectorySetpoint,
            "/fmu/in/trajectory_setpoint",
            self._on_px4_setpoint,
            px4_qos,
        )

        self.started_ns = time.monotonic_ns()
        self.sequence = 0
        self.phase = "CLEAR_BOOTSTRAP"
        self.current_state = ""
        self.planner_ready = False
        self.normal_ready_since_ns: int | None = None
        self.saw_abort = False
        self.saw_recovery = False
        self.saw_abort_candidate = False
        self.saw_px4_abort_motion = False
        self.finished = False
        self.failure = ""
        self.transitions: list[dict[str, object]] = []
        self.abort_candidate: dict[str, object] | None = None
        self.px4_abort_position_ned: list[float] | None = None
        self.position_enu = [0.0, 0.0, 5.0]
        self.velocity_enu = [0.0, 0.0, 0.0]
        self.motion_target_enu = list(self.position_enu)
        self.abort_reference_enu: list[float] | None = None
        self.maximum_abort_displacement_m = 0.0
        self.last_vehicle_publish_ns = time.monotonic_ns()
        self.last_map_publish_ns = 0
        self.map_fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(
                name="occupancy", offset=12, datatype=PointField.FLOAT32, count=1
            ),
        ]
        # Voxel centers covering the full deterministic escape/recovery area.
        # Occupancy zero certifies free space; anything outside stays unknown
        # and is therefore rejected by the planner.
        self.map_points = [
            (ix * 0.5 + 0.25, iy * 0.5 + 0.25, iz * 0.5 + 0.25, 0.0)
            for ix in range(-36, 9)
            for iy in range(-16, 17)
            for iz in range(8, 13)
        ]
        self.map_message = point_cloud2.create_cloud(
            Header(frame_id="map"), self.map_fields, self.map_points
        )
        self.create_timer(0.02, self._publish_vehicle_inputs)
        self.create_timer(0.10, self._publish_perception)

    @property
    def elapsed_s(self) -> float:
        return (time.monotonic_ns() - self.started_ns) / 1e9

    def _on_planner_ready(self, message: Bool) -> None:
        self.planner_ready = bool(message.data)

    def _on_state(self, message: SafetyState) -> None:
        name = message.state_name
        if name != self.current_state:
            self.current_state = name
            self.transitions.append(
                {
                    "elapsed_s": round(self.elapsed_s, 3),
                    "state": name,
                    "behavior": message.behavior,
                    "reason": message.reason,
                }
            )
        if name == "ABORT":
            if not self.saw_abort:
                self.abort_reference_enu = list(self.position_enu)
            self.saw_abort = True
            self.phase = "CLEAR_AFTER_ABORT"
        elif name == "RECOVERY":
            self.saw_recovery = True
        elif name == "NORMAL" and self.saw_recovery:
            self.finished = True

    def _on_safety_setpoint(self, message: ValidatedSetpoint) -> None:
        if message.candidate_id.startswith(("abort-", "recovery-")):
            self.motion_target_enu = [
                float(message.position_enu.x),
                float(message.position_enu.y),
                float(message.position_enu.z),
            ]
        if message.candidate_id.startswith("abort-"):
            self.saw_abort_candidate = True
            self.abort_candidate = {
                "candidate_id": message.candidate_id,
                "position_enu": list(self.motion_target_enu),
                "minimum_obstacle_distance_m": message.minimum_obstacle_distance_m,
                "minimum_person_distance_m": message.minimum_person_distance_m,
                "moves_toward_threat": message.moves_toward_threat,
            }

    def _on_px4_setpoint(self, message: TrajectorySetpoint) -> None:
        if self.current_state != "ABORT" or not self.saw_abort_candidate:
            return
        north, east, down = (float(value) for value in message.position)
        if east < -1e-4 and math.isfinite(north + east + down):
            self.saw_px4_abort_motion = True
            self.px4_abort_position_ned = [north, east, down]

    def _publish_vehicle_inputs(self) -> None:
        now_ns = time.monotonic_ns()
        stamp = self.get_clock().now().to_msg()
        elapsed_s = max(1e-3, (now_ns - self.last_vehicle_publish_ns) / 1e9)
        self.last_vehicle_publish_ns = now_ns
        delta = [
            target - current
            for target, current in zip(self.motion_target_enu, self.position_enu)
        ]
        distance = math.sqrt(sum(value * value for value in delta))
        maximum_step = 2.5 * elapsed_s
        scale = min(1.0, maximum_step / distance) if distance > 1e-9 else 0.0
        step = [value * scale for value in delta]
        self.position_enu = [
            current + change for current, change in zip(self.position_enu, step)
        ]
        if self.abort_reference_enu is not None:
            self.maximum_abort_displacement_m = max(
                self.maximum_abort_displacement_m,
                math.sqrt(
                    sum(
                        (value - reference) ** 2
                        for value, reference in zip(
                            self.position_enu, self.abort_reference_enu
                        )
                    )
                ),
            )
        self.velocity_enu = [change / elapsed_s for change in step]

        odometry = Odometry()
        odometry.header.stamp = stamp
        odometry.header.frame_id = "map"
        odometry.child_frame_id = "base_link"
        odometry.pose.pose.position.x = self.position_enu[0]
        odometry.pose.pose.position.y = self.position_enu[1]
        odometry.pose.pose.position.z = self.position_enu[2]
        odometry.pose.pose.orientation.w = 1.0
        odometry.twist.twist.linear.x = self.velocity_enu[0]
        odometry.twist.twist.linear.y = self.velocity_enu[1]
        odometry.twist.twist.linear.z = self.velocity_enu[2]
        self._odometry.publish(odometry)

        if now_ns - self.last_map_publish_ns >= 50_000_000:
            self.map_message.header.stamp = stamp
            self._map.publish(self.map_message)
            self.last_map_publish_ns = now_ns

        if not self.external_px4:
            status = VehicleStatus()
            status.timestamp = now_ns // 1_000
            status.nav_state = VehicleStatus.NAVIGATION_STATE_OFFBOARD
            status.arming_state = VehicleStatus.ARMING_STATE_ARMED
            self._vehicle_status.publish(status)

            vehicle = VehicleOdometry()
            vehicle.timestamp = now_ns // 1_000
            vehicle.timestamp_sample = vehicle.timestamp
            vehicle.pose_frame = VehicleOdometry.POSE_FRAME_NED
            vehicle.velocity_frame = VehicleOdometry.VELOCITY_FRAME_NED
            vehicle.position = [
                self.position_enu[1],
                self.position_enu[0],
                -self.position_enu[2],
            ]
            vehicle.q = [1.0, 0.0, 0.0, 0.0]
            vehicle.velocity = [
                self.velocity_enu[1],
                self.velocity_enu[0],
                -self.velocity_enu[2],
            ]
            vehicle.quality = 100
            self._vehicle_odometry.publish(vehicle)

        mission = ValidatedSetpoint()
        mission.header.stamp = stamp
        mission.header.frame_id = "map"
        mission.candidate_id = "smoke-mission"
        mission.position_enu.x = 1.0
        mission.position_enu.z = 5.0
        mission.minimum_obstacle_distance_m = 2.0
        mission.minimum_person_distance_m = 6.0
        mission.generated_monotonic_ns = now_ns
        mission.valid_until_monotonic_ns = now_ns + 120_000_000
        self._mission_setpoint.publish(mission)

        if self.phase == "CLEAR_BOOTSTRAP":
            if self.current_state == "NORMAL" and self.planner_ready:
                if self.normal_ready_since_ns is None:
                    self.normal_ready_since_ns = now_ns
                elif now_ns - self.normal_ready_since_ns >= 300_000_000:
                    self.phase = "SUSTAINED_THREAT"
            else:
                self.normal_ready_since_ns = None

    def _publish_perception(self) -> None:
        now_ns = time.monotonic_ns()
        envelope = ThreatObservationArray()
        envelope.header.stamp = self.get_clock().now().to_msg()
        envelope.schema_version = ThreatObservationArray.SCHEMA_VERSION
        envelope.capture_id = f"closed-loop-{self.sequence}"
        envelope.sequence = self.sequence
        envelope.capture_monotonic_ns = now_ns
        envelope.remote_started_ns = now_ns
        envelope.remote_finished_ns = now_ns
        if self.phase == "SUSTAINED_THREAT":
            threat = ThreatObservation()
            threat.track_id = "person-1"
            threat.neutral = 0.01
            threat.carrying = 0.01
            threat.pointing_like = 0.01
            threat.aiming_like = 0.96
            threat.unknown = 0.01
            threat.uav_alignment_probability = 0.96
            threat.object_association_probability = 0.96
            threat.distance_m = 10.0
            threat.track_confidence = 0.96
            threat.pose_confidence = 0.96
            threat.uncertainty = 0.04
            threat.threat_azimuth_rad = 0.0
            threat.threat_elevation_rad = 0.0
            threat.threat_position_enu.x = 10.0
            threat.threat_position_enu.z = 5.0
            threat.threat_position_valid = True
            envelope.threats.append(threat)
        self._threats.publish(envelope)
        self.sequence += 1

    def result(self) -> dict[str, object]:
        states = [str(item["state"]) for item in self.transitions]
        expected = ["CAUTION", "ABORT", "RECOVERY", "NORMAL"]
        cursor = 0
        for state in states:
            if cursor < len(expected) and state == expected[cursor]:
                cursor += 1
        checks = {
            "ordered_state_chain": cursor == len(expected),
            "abort_candidate_published": self.saw_abort_candidate,
            "px4_abort_motion_published": self.saw_px4_abort_motion,
        }
        return {
            "schema_version": 1,
            "external_px4": self.external_px4,
            "passed": all(checks.values()) and self.finished and not self.failure,
            "elapsed_s": round(self.elapsed_s, 3),
            "phase": self.phase,
            "checks": checks,
            "transitions": self.transitions,
            "abort_candidate": self.abort_candidate,
            "px4_abort_position_ned": self.px4_abort_position_ned,
            "final_position_enu": self.position_enu,
            "maximum_abort_displacement_m": self.maximum_abort_displacement_m,
            "failure": self.failure or None,
        }


def _write_atomic(path: Path, data: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o664)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout-s", type=float, default=25.0)
    parser.add_argument(
        "--external-px4",
        action="store_true",
        help="consume real PX4 DDS status/odometry instead of publishing test doubles",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("logs/integration/ros2_closed_loop_smoke.json")
    )
    arguments = parser.parse_args()
    if arguments.timeout_s <= 0.0:
        parser.error("--timeout-s must be positive")

    rclpy.init()
    node = ClosedLoopProbe(external_px4=arguments.external_px4)
    deadline = time.monotonic() + arguments.timeout_s
    try:
        while rclpy.ok() and not node.finished and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
        if not node.finished:
            node.failure = "scenario_timeout"
        result = node.result()
        _write_atomic(arguments.output.resolve(), result)
        print(json.dumps(result, separators=(",", ":"), sort_keys=True))
        return 0 if result["passed"] else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
