from __future__ import annotations

import math
import time
from pathlib import Path

import rclpy
from omni_safety.config import load_system_config
from omni_safety.flight_guard import (
    FlightCommandGuard,
    ValidatedSafetySetpoint,
    VehicleEstimate,
)
from omni_safety.models import SafetyState
from omni_safety.paths import ProjectPaths
from omni_safety.ports import Position3D
from omni_safety_interfaces.msg import SafetyState as SafetyStateMsg
from omni_safety_interfaces.msg import ValidatedSetpoint
from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleOdometry, VehicleStatus
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_srvs.srv import SetBool


STATE_BY_CODE = {
    SafetyStateMsg.NORMAL: SafetyState.NORMAL,
    SafetyStateMsg.CAUTION: SafetyState.CAUTION,
    SafetyStateMsg.ABORT: SafetyState.ABORT,
    SafetyStateMsg.RECOVERY: SafetyState.RECOVERY,
}


class Px4CommandGuardNode(Node):
    """Single owner of PX4 offboard topics for mission and safety setpoints."""

    def __init__(self) -> None:
        super().__init__("omni_px4_command_guard")
        self.declare_parameter("project_root", str(Path.cwd()))
        root = Path(self.get_parameter("project_root").value).resolve()
        ProjectPaths(root).create_all()
        config = load_system_config(root / "config" / "system.json")
        self._guard = FlightCommandGuard(config.flight)
        self._flight_config = config.flight
        self._state = SafetyState.NORMAL
        self._offboard_enabled = False
        self._offboard_authorized = False
        self._estimate: VehicleEstimate | None = None
        self._mission_setpoint: ValidatedSafetySetpoint | None = None
        self._setpoint: ValidatedSafetySetpoint | None = None

        px4_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        reliable_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        internal_setpoint_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.create_subscription(
            VehicleStatus, "/fmu/out/vehicle_status_v1", self._on_status, px4_qos
        )
        self.create_subscription(
            VehicleOdometry, "/fmu/out/vehicle_odometry", self._on_odometry, px4_qos
        )
        self.create_subscription(
            SafetyStateMsg, "/omni/safety/state", self._on_state, reliable_qos
        )
        self.create_subscription(
            ValidatedSetpoint,
            "/omni/planner/validated_setpoint",
            self._on_safety_setpoint,
            internal_setpoint_qos,
        )
        self.create_subscription(
            ValidatedSetpoint,
            "/omni/mission/validated_setpoint",
            self._on_mission_setpoint,
            internal_setpoint_qos,
        )
        self.create_service(
            SetBool, "/omni/flight/authorize_offboard", self._authorize_offboard
        )
        self._offboard_publisher = self.create_publisher(
            OffboardControlMode, "/fmu/in/offboard_control_mode", px4_qos
        )
        self._trajectory_publisher = self.create_publisher(
            TrajectorySetpoint, "/fmu/in/trajectory_setpoint", px4_qos
        )
        self._timer = self.create_timer(1.0 / config.loops.base_control_hz, self._tick)

    def _on_status(self, message: VehicleStatus) -> None:
        enabled = message.nav_state == message.NAVIGATION_STATE_OFFBOARD
        if self._offboard_enabled and not enabled:
            self._offboard_authorized = False
            self.get_logger().warning(
                "PX4 left offboard; operator authorization was cleared"
            )
        self._offboard_enabled = enabled

    def _on_odometry(self, message: VehicleOdometry) -> None:
        # PX4 NED -> ROS ENU. Unsupported frames invalidate the estimate.
        if (
            message.pose_frame != message.POSE_FRAME_NED
            or message.velocity_frame != message.VELOCITY_FRAME_NED
        ):
            self._estimate = None
            return
        state_values = tuple(message.position) + tuple(message.velocity)
        position_variance = tuple(message.position_variance)
        velocity_variance = tuple(message.velocity_variance)
        variances = position_variance + velocity_variance
        if (
            not all(math.isfinite(float(value)) for value in state_values + variances)
            or any(float(value) < 0.0 for value in variances)
            or max(position_variance) > self._flight_config.maximum_position_variance_m2
            or max(velocity_variance) > self._flight_config.maximum_velocity_variance_m2ps2
        ):
            self._estimate = None
            return
        self._estimate = VehicleEstimate(
            sample_monotonic_ns=time.monotonic_ns(),
            position_enu=Position3D(
                message.position[1], message.position[0], -message.position[2]
            ),
            velocity_enu=Position3D(
                message.velocity[1], message.velocity[0], -message.velocity[2]
            ),
            quality=int(message.quality),
        )

    def _authorize_offboard(
        self, request: SetBool.Request, response: SetBool.Response
    ) -> SetBool.Response:
        if request.data:
            now_ns = time.monotonic_ns()
            if self._estimate is None:
                response.success = False
                response.message = "rejected: valid PX4 NED odometry is unavailable"
                return response
            age_ms = (now_ns - self._estimate.sample_monotonic_ns) / 1_000_000.0
            if (
                age_ms < 0.0
                or age_ms > self._flight_config.odometry_reject_after_ms
                or self._estimate.quality < 0
            ):
                response.success = False
                response.message = "rejected: PX4 odometry is stale or invalid"
                return response
        self._offboard_authorized = bool(request.data)
        response.success = True
        response.message = (
            "offboard heartbeat prestream authorized"
            if request.data
            else "offboard authorization cleared"
        )
        self.get_logger().info(response.message)
        return response

    def _on_state(self, message: SafetyStateMsg) -> None:
        state = STATE_BY_CODE.get(message.state)
        if state is None:
            self.get_logger().error(f"ignored unknown safety state code: {message.state}")
            return
        self._state = state

    @staticmethod
    def _decode_setpoint(message: ValidatedSetpoint) -> ValidatedSafetySetpoint:
        return ValidatedSafetySetpoint(
            candidate_id=message.candidate_id,
            generated_monotonic_ns=int(message.generated_monotonic_ns),
            valid_until_monotonic_ns=int(message.valid_until_monotonic_ns),
            position_enu=Position3D(
                message.position_enu.x,
                message.position_enu.y,
                message.position_enu.z,
            ),
            velocity_enu=Position3D(
                message.velocity_enu.x,
                message.velocity_enu.y,
                message.velocity_enu.z,
            ),
            minimum_obstacle_distance_m=message.minimum_obstacle_distance_m,
            minimum_person_distance_m=message.minimum_person_distance_m,
            dynamic_collision_probability=message.dynamic_collision_probability,
            moves_toward_threat=message.moves_toward_threat,
        )

    def _on_mission_setpoint(self, message: ValidatedSetpoint) -> None:
        self._mission_setpoint = self._decode_setpoint(message)

    def _on_safety_setpoint(self, message: ValidatedSetpoint) -> None:
        self._setpoint = self._decode_setpoint(message)

    def _tick(self) -> None:
        now_ns = time.monotonic_ns()
        decision = self._guard.decide(
            now_ns=now_ns,
            state=self._state,
            offboard_enabled=self._offboard_enabled,
            estimate=self._estimate,
            offboard_authorized=self._offboard_authorized,
            mission_setpoint=self._mission_setpoint,
            safety_setpoint=self._setpoint,
        )
        if decision.action == "FAILSAFE_RELEASE":
            if self._offboard_authorized:
                self.get_logger().warning(
                    f"offboard authorization cleared: {decision.reason}"
                )
            self._offboard_authorized = False
        if not decision.publish_offboard_heartbeat:
            return
        heartbeat = OffboardControlMode()
        heartbeat.timestamp = now_ns // 1_000
        heartbeat.position = True
        heartbeat.velocity = False
        heartbeat.acceleration = False
        heartbeat.attitude = False
        heartbeat.body_rate = False
        heartbeat.thrust_and_torque = False
        heartbeat.direct_actuator = False
        self._offboard_publisher.publish(heartbeat)

        if decision.setpoint is None:
            return

        source = decision.setpoint
        output = TrajectorySetpoint()
        output.timestamp = source.timestamp_us
        output.position = [
            float(source.position_ned.x),
            float(source.position_ned.y),
            float(source.position_ned.z),
        ]
        output.velocity = [
            float(source.velocity_ned.x),
            float(source.velocity_ned.y),
            float(source.velocity_ned.z),
        ]
        output.acceleration = [math.nan, math.nan, math.nan]
        output.jerk = [math.nan, math.nan, math.nan]
        output.yaw = source.yaw_ned
        output.yawspeed = math.nan
        self._trajectory_publisher.publish(output)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = Px4CommandGuardNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
