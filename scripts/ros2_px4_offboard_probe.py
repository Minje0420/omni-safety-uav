#!/usr/bin/env python3
"""Verify the operator-authorized, non-arming PX4 offboard handshake."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import rclpy
from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleCommandAck,
    VehicleOdometry,
    VehicleStatus,
)
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_srvs.srv import SetBool


class OffboardProbe(Node):
    def __init__(self) -> None:
        super().__init__("omni_px4_offboard_probe")
        px4_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.status: VehicleStatus | None = None
        self.odometry: VehicleOdometry | None = None
        self.heartbeat_count = 0
        self.trajectory_count = 0
        self.trajectory_before_offboard = 0
        self.first_offboard_monotonic: float | None = None
        self.last_ack: VehicleCommandAck | None = None
        self.create_subscription(
            VehicleStatus, "/fmu/out/vehicle_status_v1", self._on_status, px4_qos
        )
        self.create_subscription(
            VehicleOdometry, "/fmu/out/vehicle_odometry", self._on_odometry, px4_qos
        )
        self.create_subscription(
            OffboardControlMode,
            "/fmu/in/offboard_control_mode",
            self._on_heartbeat,
            px4_qos,
        )
        self.create_subscription(
            TrajectorySetpoint,
            "/fmu/in/trajectory_setpoint",
            self._on_trajectory,
            px4_qos,
        )
        self.create_subscription(
            VehicleCommandAck,
            "/fmu/out/vehicle_command_ack",
            self._on_ack,
            px4_qos,
        )
        self.command_publisher = self.create_publisher(
            VehicleCommand, "/fmu/in/vehicle_command", px4_qos
        )
        self.authorization = self.create_client(
            SetBool, "/omni/flight/authorize_offboard"
        )

    def _on_status(self, message: VehicleStatus) -> None:
        self.status = message
        if (
            message.nav_state == message.NAVIGATION_STATE_OFFBOARD
            and self.first_offboard_monotonic is None
        ):
            self.first_offboard_monotonic = time.monotonic()

    def _on_odometry(self, message: VehicleOdometry) -> None:
        self.odometry = message

    def _on_heartbeat(self, _message: OffboardControlMode) -> None:
        self.heartbeat_count += 1

    def _on_trajectory(self, _message: TrajectorySetpoint) -> None:
        self.trajectory_count += 1
        if self.first_offboard_monotonic is None:
            self.trajectory_before_offboard += 1

    def _on_ack(self, message: VehicleCommandAck) -> None:
        if message.command == VehicleCommand.VEHICLE_CMD_DO_SET_MODE:
            self.last_ack = message

    def request_authorization(self, enabled: bool) -> tuple[bool, str]:
        if not self.authorization.wait_for_service(timeout_sec=5.0):
            raise RuntimeError("offboard authorization service unavailable")
        request = SetBool.Request()
        request.data = enabled
        future = self.authorization.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
        if not future.done() or future.result() is None:
            raise RuntimeError("offboard authorization service timed out")
        response = future.result()
        return bool(response.success), str(response.message)

    def publish_offboard_mode_command(self) -> None:
        command = VehicleCommand()
        command.timestamp = self.get_clock().now().nanoseconds // 1_000
        command.param1 = 1.0  # MAV_MODE_FLAG_CUSTOM_MODE_ENABLED
        command.param2 = 6.0  # PX4_CUSTOM_MAIN_MODE_OFFBOARD
        command.command = VehicleCommand.VEHICLE_CMD_DO_SET_MODE
        command.target_system = 1
        command.target_component = 1
        command.source_system = 1
        command.source_component = 191
        command.confirmation = 0
        command.from_external = True
        self.command_publisher.publish(command)


def wait_until(node: OffboardProbe, predicate, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.05)
        if predicate():
            return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=Path("logs/sitl/px4_offboard_handshake.json")
    )
    args = parser.parse_args()

    rclpy.init()
    node = OffboardProbe()
    started = time.monotonic()
    try:
        if not wait_until(
            node, lambda: node.status is not None and node.odometry is not None, 8.0
        ):
            raise RuntimeError("PX4 status/odometry not received")
        assert node.status is not None
        if node.status.arming_state != node.status.ARMING_STATE_DISARMED:
            raise RuntimeError("probe refuses to run unless PX4 is disarmed")

        success, authorization_message = node.request_authorization(True)
        if not success:
            raise RuntimeError(authorization_message)
        authorized_at = time.monotonic()
        if not wait_until(
            node,
            lambda: node.heartbeat_count >= 20
            and time.monotonic() - authorized_at >= 1.1,
            5.0,
        ):
            raise RuntimeError(
                "authorized heartbeat prestream was not observed; "
                f"received={node.heartbeat_count}"
            )
        if node.trajectory_before_offboard:
            raise RuntimeError("trajectory was published before PX4 entered offboard")

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            node.publish_offboard_mode_command()
            for _ in range(4):
                rclpy.spin_once(node, timeout_sec=0.05)
            if (
                node.status is not None
                and node.status.nav_state == node.status.NAVIGATION_STATE_OFFBOARD
            ):
                break
        else:
            ack = None if node.last_ack is None else int(node.last_ack.result)
            raise RuntimeError(f"PX4 did not enter offboard; last mode ack={ack}")

        if not wait_until(node, lambda: node.trajectory_count > 0, 3.0):
            raise RuntimeError("guard did not publish hold trajectory in offboard")
        assert node.status is not None
        if node.status.arming_state != node.status.ARMING_STATE_DISARMED:
            raise RuntimeError("PX4 armed unexpectedly during handshake")

        success, clear_message = node.request_authorization(False)
        if not success:
            raise RuntimeError(clear_message)
        report = {
            "schema_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": round(time.monotonic() - started, 3),
            "checks": {
                "initially_disarmed": True,
                "operator_authorization_accepted": True,
                "heartbeat_prestream_observed": True,
                "no_trajectory_before_offboard": True,
                "px4_entered_offboard": True,
                "guard_hold_trajectory_observed": True,
                "remained_disarmed": True,
                "authorization_cleared": True,
            },
            "heartbeat_count": node.heartbeat_count,
            "trajectory_count": node.trajectory_count,
            "final_nav_state": int(node.status.nav_state),
            "final_arming_state": int(node.status.arming_state),
            "mode_command_ack": (
                None if node.last_ack is None else int(node.last_ack.result)
            ),
            "authorization_message": authorization_message,
            "clear_message": clear_message,
        }
        output = args.output.resolve()
        project_root = Path(__file__).resolve().parents[1]
        if not output.is_relative_to((project_root / "logs").resolve()):
            raise RuntimeError("probe report must remain under project logs/")
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.chmod(temporary, 0o664)
        temporary.replace(output)
        print(json.dumps(report, separators=(",", ":")))
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
