from __future__ import annotations

import secrets
import time
from math import atan2, hypot, isfinite, sqrt
from pathlib import Path

import rclpy
from nav_msgs.msg import Odometry
from omni_safety.config import load_system_config
from omni_safety.indoor_route import IndoorEscapeRoute, IndoorEscapeRoutePlanner
from omni_safety.models import SafetyState
from omni_safety.paths import ProjectPaths
from omni_safety.ports import Position3D, TrajectoryCandidate
from omni_safety.safety_planner import (
    SafetyTrajectorySampler,
    validated_setpoint_from_trajectory,
)
from omni_safety.trajectory_validation import DynamicPerson, RawTrajectory, SpatialHashMap
from omni_safety_interfaces.msg import SafetyState as SafetyStateMsg
from omni_safety_interfaces.msg import ValidatedSetpoint
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Bool


STATE_BY_CODE = {
    SafetyStateMsg.NORMAL: SafetyState.NORMAL,
    SafetyStateMsg.CAUTION: SafetyState.CAUTION,
    SafetyStateMsg.ABORT: SafetyState.ABORT,
    SafetyStateMsg.RECOVERY: SafetyState.RECOVERY,
}


def _rotate_body_to_map(
    vector: Position3D, quaternion: tuple[float, float, float, float]
) -> Position3D:
    """Rotate an Odometry child-frame vector with a unit (x,y,z,w) quaternion."""

    qx, qy, qz, qw = quaternion
    tx = 2.0 * (qy * vector.z - qz * vector.y)
    ty = 2.0 * (qz * vector.x - qx * vector.z)
    tz = 2.0 * (qx * vector.y - qy * vector.x)
    return Position3D(
        vector.x + qw * tx + qy * tz - qz * ty,
        vector.y + qw * ty + qz * tx - qx * tz,
        vector.z + qw * tz + qx * ty - qy * tx,
    )


def _bounded(vector: Position3D, maximum: float) -> Position3D:
    magnitude = sqrt(vector.x**2 + vector.y**2 + vector.z**2)
    if magnitude <= maximum or magnitude <= 1e-9:
        return vector
    scale = maximum / magnitude
    return Position3D(vector.x * scale, vector.y * scale, vector.z * scale)


class SafetyPlannerNode(Node):
    """Onboard fallback planner with independent map/person validation.

    This node only creates short, level mission-abort and reference-recovery
    trajectories. It cannot publish PX4 topics; the command guard remains the
    sole final authority.
    """

    def __init__(self) -> None:
        super().__init__("omni_safety_planner")
        self.declare_parameter("project_root", str(Path.cwd()))
        self.declare_parameter("map_frame", "map")
        root = Path(self.get_parameter("project_root").value).resolve()
        ProjectPaths(root).create_all()
        self._config = load_system_config(root / "config" / "system.json")
        self._sampler = SafetyTrajectorySampler(
            self._config.planning,
            self._config.flight,
            self._config.vehicle,
            self._config.mapping,
        )
        self._route_planner = IndoorEscapeRoutePlanner(
            self._config.planning,
            self._config.flight,
            self._config.vehicle,
            self._config.mapping,
        )
        self._map_frame = str(self.get_parameter("map_frame").value)
        self._state = SafetyState.NORMAL
        self._behavior = "FAILSAFE_HOLD"
        self._last_state_ns: int | None = None
        self._last_odometry_ns: int | None = None
        self._last_map_ns: int | None = None
        self._position: Position3D | None = None
        self._velocity = Position3D(0.0, 0.0, 0.0)
        self._acceleration = Position3D(0.0, 0.0, 0.0)
        self._map: SpatialHashMap | None = None
        self._threat: tuple[str, Position3D] | None = None
        self._people: tuple[DynamicPerson, ...] = ()
        self._recovery_reference: Position3D | None = None
        self._abort_maneuver_seed: int | None = None
        self._abort_chunk_index = 0
        self._abort_chunk_started_ns: int | None = None
        self._active_abort_raw: RawTrajectory | None = None
        self._escape_route: IndoorEscapeRoute | None = None
        self._last_escape_route_ns: int | None = None
        self._recovery_route: IndoorEscapeRoute | None = None
        self._last_recovery_route_ns: int | None = None
        self._active_recovery_raw: RawTrajectory | None = None
        self._recovery_chunk_started_ns: int | None = None

        sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        state_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(
            SafetyStateMsg, "/omni/safety/state", self._on_state, state_qos
        )
        self.create_subscription(
            Odometry, "/omni/navigation/odometry", self._on_odometry, sensor_qos
        )
        self.create_subscription(
            PointCloud2, "/omni/navigation/map", self._on_map, sensor_qos
        )
        self._ready_publisher = self.create_publisher(
            Bool, "/omni/planner/ready", sensor_qos
        )
        self._setpoint_publisher = self.create_publisher(
            ValidatedSetpoint, "/omni/planner/validated_setpoint", sensor_qos
        )
        self._timer = self.create_timer(
            1.0 / self._config.loops.avoidance_hz, self._tick
        )

    def _on_state(self, message: SafetyStateMsg) -> None:
        previous_state = self._state
        state = STATE_BY_CODE.get(message.state)
        if state is None:
            self.get_logger().error(f"ignored unknown safety state: {message.state}")
            return
        self._state = state
        if state is SafetyState.ABORT and previous_state is not SafetyState.ABORT:
            self._abort_maneuver_seed = secrets.randbits(64)
            self._abort_chunk_index = 0
            self._abort_chunk_started_ns = None
            self._active_abort_raw = None
            self._escape_route = None
            self._last_escape_route_ns = None
        elif state is not SafetyState.ABORT and previous_state is SafetyState.ABORT:
            self._abort_chunk_started_ns = None
            self._active_abort_raw = None
            self._escape_route = None
            self._last_escape_route_ns = None
        if state is SafetyState.RECOVERY and previous_state is not SafetyState.RECOVERY:
            self._recovery_route = None
            self._last_recovery_route_ns = None
            self._active_recovery_raw = None
            self._recovery_chunk_started_ns = None
        elif state is not SafetyState.RECOVERY and previous_state is SafetyState.RECOVERY:
            self._recovery_route = None
            self._last_recovery_route_ns = None
            self._active_recovery_raw = None
            self._recovery_chunk_started_ns = None
        self._behavior = message.behavior
        self._last_state_ns = time.monotonic_ns()
        if (
            message.threat_valid
            and message.threat_position_valid
            and message.primary_track_id
        ):
            point = message.threat_position_enu
            if all(isfinite(value) for value in (point.x, point.y, point.z)):
                self._threat = (
                    message.primary_track_id,
                    Position3D(point.x, point.y, point.z),
                )
        person_lengths = {
            len(message.person_track_ids),
            len(message.person_positions_enu),
            len(message.person_velocities_enu),
            len(message.person_observed_monotonic_ns),
            len(message.person_position_sigma_m),
        }
        if len(person_lengths) != 1:
            self._people = ()
            self.get_logger().error("rejected mismatched person safety arrays")
        else:
            people = []
            for track_id, position, velocity, observed_ns, sigma_m in zip(
                message.person_track_ids,
                message.person_positions_enu,
                message.person_velocities_enu,
                message.person_observed_monotonic_ns,
                message.person_position_sigma_m,
            ):
                values = (
                    position.x,
                    position.y,
                    position.z,
                    velocity.x,
                    velocity.y,
                    velocity.z,
                    sigma_m,
                )
                if not track_id or not all(isfinite(value) for value in values) or sigma_m < 0.0:
                    self._people = ()
                    self.get_logger().error("rejected invalid person safety state")
                    break
                people.append(
                    DynamicPerson(
                        track_id,
                        Position3D(position.x, position.y, position.z),
                        Position3D(velocity.x, velocity.y, velocity.z),
                        int(observed_ns),
                        float(sigma_m),
                    )
                )
            else:
                self._people = tuple(people)
        if message.recovery_reference_valid:
            point = message.recovery_reference_enu
            if all(isfinite(value) for value in (point.x, point.y, point.z)):
                self._recovery_reference = Position3D(point.x, point.y, point.z)
        if state is SafetyState.NORMAL:
            self._threat = None
            self._recovery_reference = None
            self._abort_maneuver_seed = None
            self._active_abort_raw = None
            self._escape_route = None
            self._last_escape_route_ns = None
            self._recovery_route = None
            self._last_recovery_route_ns = None
            self._active_recovery_raw = None
            self._recovery_chunk_started_ns = None

    def _on_odometry(self, message: Odometry) -> None:
        if message.header.frame_id != self._map_frame:
            self._position = None
            self._last_odometry_ns = None
            self.get_logger().warning(
                f"odometry frame must be {self._map_frame!r}, got {message.header.frame_id!r}"
            )
            return
        point = message.pose.pose.position
        orientation = message.pose.pose.orientation
        linear = message.twist.twist.linear
        values = (
            float(point.x),
            float(point.y),
            float(point.z),
            float(orientation.x),
            float(orientation.y),
            float(orientation.z),
            float(orientation.w),
            float(linear.x),
            float(linear.y),
            float(linear.z),
        )
        if not all(isfinite(value) for value in values):
            self._position = None
            self._last_odometry_ns = None
            return
        stamp_ns = int(message.header.stamp.sec) * 1_000_000_000 + int(
            message.header.stamp.nanosec
        )
        ros_now_ns = self.get_clock().now().nanoseconds
        if stamp_ns <= 0 or stamp_ns > ros_now_ns:
            self._position = None
            self._last_odometry_ns = None
            self.get_logger().warning(
                "odometry needs a non-future sensor timestamp"
            )
            return
        quaternion = values[3:7]
        quaternion_norm = sqrt(sum(value * value for value in quaternion))
        if abs(quaternion_norm - 1.0) > 0.02:
            self._position = None
            self._last_odometry_ns = None
            self.get_logger().warning("rejected odometry with non-unit orientation")
            return
        normalized = tuple(value / quaternion_norm for value in quaternion)
        velocity = _rotate_body_to_map(Position3D(*values[7:10]), normalized)
        received_ns = time.monotonic_ns()
        sample_monotonic_ns = received_ns - (ros_now_ns - stamp_ns)
        if self._last_odometry_ns is not None:
            elapsed_s = (sample_monotonic_ns - self._last_odometry_ns) / 1e9
            if 1e-4 < elapsed_s < 0.5:
                estimate = Position3D(
                    (velocity.x - self._velocity.x) / elapsed_s,
                    (velocity.y - self._velocity.y) / elapsed_s,
                    (velocity.z - self._velocity.z) / elapsed_s,
                )
                estimate = _bounded(
                    estimate, self._config.vehicle.maximum_acceleration_mps2
                )
                self._acceleration = Position3D(
                    0.65 * self._acceleration.x + 0.35 * estimate.x,
                    0.65 * self._acceleration.y + 0.35 * estimate.y,
                    0.65 * self._acceleration.z + 0.35 * estimate.z,
                )
        self._position = Position3D(*values[:3])
        self._velocity = velocity
        self._last_odometry_ns = sample_monotonic_ns

    def _on_map(self, message: PointCloud2) -> None:
        if message.header.frame_id != self._map_frame:
            self._map = None
            self._last_map_ns = None
            self.get_logger().warning(
                f"point cloud frame must be {self._map_frame!r}, got {message.header.frame_id!r}"
            )
            return
        try:
            stamp_ns = int(message.header.stamp.sec) * 1_000_000_000 + int(
                message.header.stamp.nanosec
            )
            ros_now_ns = self.get_clock().now().nanoseconds
            if stamp_ns <= 0 or stamp_ns > ros_now_ns:
                raise ValueError("point cloud needs a non-future sensor timestamp")
            sensor_age_ns = ros_now_ns - stamp_ns
            field_names = {field.name for field in message.fields}
            has_occupancy = "occupancy" in field_names
            if self._config.mapping.unknown_is_occupied and not has_occupancy:
                raise ValueError(
                    "map must label occupied and known-free voxels when unknown is occupied"
                )
            points = []
            known_free = []
            requested_fields = (
                ("x", "y", "z", "occupancy")
                if has_occupancy
                else ("x", "y", "z")
            )
            for raw in point_cloud2.read_points(
                message, field_names=requested_fields, skip_nans=True
            ):
                values = (float(raw[0]), float(raw[1]), float(raw[2]))
                if not all(isfinite(value) for value in values):
                    continue
                point = Position3D(*values)
                if has_occupancy:
                    occupancy = float(raw[3])
                    if not isfinite(occupancy) or not 0.0 <= occupancy <= 1.0:
                        raise ValueError("map occupancy must be finite and in [0, 1]")
                    if occupancy >= 0.5:
                        points.append(point)
                    else:
                        known_free.append(point)
                else:
                    points.append(point)
                if (
                    len(points) + len(known_free)
                    > self._config.planning.maximum_map_points
                ):
                    raise ValueError("point cloud exceeds configured point limit")
            if self._config.mapping.unknown_is_occupied and not known_free:
                raise ValueError("map contains no certified free voxels")
            self._map = SpatialHashMap(
                points,
                voxel_size_m=self._config.planning.voxel_size_m,
                known_free_points=known_free,
                enforce_known_free=self._config.mapping.unknown_is_occupied,
            )
            self._last_map_ns = time.monotonic_ns() - sensor_age_ns
        except Exception as error:
            self._map = None
            self._last_map_ns = None
            self.get_logger().error(f"rejected point cloud: {error}")

    @staticmethod
    def _fresh(last_ns: int | None, now_ns: int, limit_ms: float) -> bool:
        if last_ns is None:
            return False
        age_ns = now_ns - last_ns
        return 0 <= age_ns <= int(limit_ms * 1_000_000)

    def _tick(self) -> None:
        now_ns = time.monotonic_ns()
        ready = bool(
            self._position is not None
            and self._map is not None
            and self._fresh(
                self._last_odometry_ns,
                now_ns,
                self._config.flight.odometry_reject_after_ms,
            )
            and self._fresh(
                self._last_map_ns,
                now_ns,
                self._config.flight.map_reject_after_ms,
            )
            and self._fresh(
                self._last_state_ns,
                now_ns,
                self._config.flight.planner_heartbeat_reject_after_ms,
            )
        )
        ready_message = Bool()
        ready_message.data = ready
        self._ready_publisher.publish(ready_message)
        if not ready or self._position is None or self._map is None:
            return

        trajectories = ()
        people = self._people
        threat_position = None
        selected: TrajectoryCandidate | None = None
        raw: RawTrajectory | None = None
        trajectory_elapsed_s = 0.0
        map_age_s = (now_ns - self._last_map_ns) / 1e9
        if self._state is SafetyState.ABORT and self._behavior == "SAFE_DISTANCE":
            if self._threat is None or self._recovery_reference is None:
                return
            _track_id, threat_position = self._threat
            azimuth = atan2(
                threat_position.y - self._recovery_reference.y,
                threat_position.x - self._recovery_reference.x,
            )
            elevation = atan2(
                threat_position.z - self._recovery_reference.z,
                hypot(
                    threat_position.x - self._recovery_reference.x,
                    threat_position.y - self._recovery_reference.y,
                ),
            )
            route_period_ns = int(
                1_000_000_000 / self._config.planning.escape_route_hz
            )
            if (
                self._last_escape_route_ns is None
                or now_ns - self._last_escape_route_ns >= route_period_ns
            ):
                self._escape_route = self._route_planner.plan(
                    current=self._position,
                    threat_position_enu=threat_position,
                    current_velocity_enu=self._velocity,
                    static_map=self._map,
                    map_age_s=map_age_s,
                    generated_ns=now_ns,
                )
                self._last_escape_route_ns = now_ns
            if self._active_abort_raw is not None and self._abort_chunk_started_ns is not None:
                trajectory_elapsed_s = (now_ns - self._abort_chunk_started_ns) / 1e9
                if trajectory_elapsed_s < self._config.planning.escape_chunk_commit_s:
                    selected, _ = self._sampler.validate_and_select(
                        (self._active_abort_raw,),
                        now_ns=now_ns,
                        static_map=self._map,
                        people=people,
                        threat_position_enu=threat_position,
                        map_age_s=map_age_s,
                    )
                    if selected is not None:
                        raw = self._active_abort_raw
            if selected is None:
                trajectories = self._sampler.abort_candidates(
                    self._position,
                    azimuth,
                    now_ns,
                    escape_origin_enu=self._recovery_reference,
                    current_velocity_enu=self._velocity,
                    current_acceleration_enu=self._acceleration,
                    threat_elevation_rad=elevation,
                    maneuver_seed=self._abort_maneuver_seed or 0,
                    chunk_index=self._abort_chunk_index,
                    threat_position_enu=threat_position,
                    route_waypoint_enu=(
                        self._escape_route.next_waypoint_enu
                        if self._escape_route is not None
                        else None
                    ),
                )
                selected, _ = self._sampler.validate_and_select(
                    trajectories,
                    now_ns=now_ns,
                    static_map=self._map,
                    people=people,
                    threat_position_enu=threat_position,
                    map_age_s=map_age_s,
                )
                if selected is not None:
                    raw = next(
                        item
                        for item in trajectories
                        if item.candidate_id == selected.candidate_id
                    )
                    self._active_abort_raw = raw
                    self._abort_chunk_started_ns = now_ns
                    self._abort_chunk_index += 1
                    trajectory_elapsed_s = 0.0
        elif (
            self._state is SafetyState.RECOVERY
            and self._behavior == "RETURN_REFERENCE"
            and self._recovery_reference is not None
        ):
            recovery_error = sqrt(
                (self._position.x - self._recovery_reference.x) ** 2
                + (self._position.y - self._recovery_reference.y) ** 2
                + (self._position.z - self._recovery_reference.z) ** 2
            )
            speed = sqrt(
                self._velocity.x**2
                + self._velocity.y**2
                + self._velocity.z**2
            )
            if (
                recovery_error
                <= self._config.flight.recovery_position_tolerance_m
                and speed <= self._config.flight.vehicle_settled_speed_mps
            ):
                # Stop publishing new motion chunks inside the terminal
                # capture envelope.  The short-lived previous setpoint then
                # expires and the sole PX4 command guard publishes a measured
                # position hold while the supervisor verifies settle time.
                self._active_recovery_raw = None
                self._recovery_chunk_started_ns = None
                return
            route_period_ns = int(
                1_000_000_000 / self._config.planning.escape_route_hz
            )
            if (
                self._last_recovery_route_ns is None
                or now_ns - self._last_recovery_route_ns >= route_period_ns
            ):
                self._recovery_route = self._route_planner.plan_to_goal(
                    current=self._position,
                    goal_enu=self._recovery_reference,
                    current_velocity_enu=self._velocity,
                    static_map=self._map,
                    map_age_s=map_age_s,
                    generated_ns=now_ns,
                )
                self._last_recovery_route_ns = now_ns
            if (
                self._active_recovery_raw is not None
                and self._recovery_chunk_started_ns is not None
            ):
                trajectory_elapsed_s = (
                    now_ns - self._recovery_chunk_started_ns
                ) / 1e9
                if trajectory_elapsed_s < self._config.planning.recovery_chunk_commit_s:
                    selected, _ = self._sampler.validate_and_select(
                        (self._active_recovery_raw,),
                        now_ns=now_ns,
                        static_map=self._map,
                        people=people,
                        map_age_s=map_age_s,
                    )
                    if selected is not None:
                        raw = self._active_recovery_raw
            if selected is None:
                trajectories = self._sampler.recovery_candidates(
                    self._position,
                    self._recovery_reference,
                    now_ns,
                    current_velocity_enu=self._velocity,
                    current_acceleration_enu=self._acceleration,
                    route_waypoint_enu=(
                        self._recovery_route.next_waypoint_enu
                        if self._recovery_route is not None
                        else None
                    ),
                )
                selected, _ = self._sampler.validate_and_select(
                    trajectories,
                    now_ns=now_ns,
                    static_map=self._map,
                    people=people,
                    map_age_s=map_age_s,
                )
                if selected is not None:
                    raw = next(
                        item
                        for item in trajectories
                        if item.candidate_id == selected.candidate_id
                    )
                    self._active_recovery_raw = raw
                    self._recovery_chunk_started_ns = now_ns
                    trajectory_elapsed_s = 0.0
        else:
            return

        if selected is None and trajectories:
            selected, _validations = self._sampler.validate_and_select(
                trajectories,
                now_ns=now_ns,
                static_map=self._map,
                people=people,
                threat_position_enu=threat_position,
                map_age_s=map_age_s,
            )
        if selected is None:
            return
        if raw is None:
            raw = next(
                item for item in trajectories if item.candidate_id == selected.candidate_id
            )
        setpoint = validated_setpoint_from_trajectory(
            raw,
            selected,
            validated_monotonic_ns=now_ns,
            valid_for_ms=self._config.flight.safety_setpoint_reject_after_ms,
            lookahead_s=(
                self._config.planning.command_lookahead_s
                + self._sampler.command_activation_delay_s
            ),
            trajectory_elapsed_s=trajectory_elapsed_s,
        )
        output = ValidatedSetpoint()
        output.header.stamp = self.get_clock().now().to_msg()
        output.header.frame_id = self._map_frame
        output.candidate_id = setpoint.candidate_id
        output.position_enu.x = setpoint.position_enu.x
        output.position_enu.y = setpoint.position_enu.y
        output.position_enu.z = setpoint.position_enu.z
        output.velocity_enu.x = setpoint.velocity_enu.x
        output.velocity_enu.y = setpoint.velocity_enu.y
        output.velocity_enu.z = setpoint.velocity_enu.z
        output.minimum_obstacle_distance_m = setpoint.minimum_obstacle_distance_m
        output.minimum_person_distance_m = setpoint.minimum_person_distance_m
        output.dynamic_collision_probability = setpoint.dynamic_collision_probability
        output.moves_toward_threat = setpoint.moves_toward_threat
        output.generated_monotonic_ns = setpoint.generated_monotonic_ns
        output.valid_until_monotonic_ns = setpoint.valid_until_monotonic_ns
        self._setpoint_publisher.publish(output)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = SafetyPlannerNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
