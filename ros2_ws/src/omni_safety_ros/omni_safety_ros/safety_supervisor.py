from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from math import isfinite, sqrt
from pathlib import Path

import rclpy
from omni_safety.config import load_system_config
from omni_safety.experiment_log import ExperimentLogger, configuration_sha256
from omni_safety.models import (
    ActionScores,
    FrameStamp,
    PerceptionFreshness,
    SafetyState,
    ThreatObservation,
)
from omni_safety.paths import ProjectPaths
from omni_safety.runtime import SafetyRuntime
from omni_safety.state_machine import SafetyInputs
from omni_safety_interfaces.msg import SafetyState as SafetyStateMsg
from omni_safety_interfaces.msg import ThreatObservationArray
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Point, Vector3
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Bool, String
from std_srvs.srv import SetBool


STATE_CODES = {
    SafetyState.NORMAL: SafetyStateMsg.NORMAL,
    SafetyState.CAUTION: SafetyStateMsg.CAUTION,
    SafetyState.ABORT: SafetyStateMsg.ABORT,
    SafetyState.RECOVERY: SafetyStateMsg.RECOVERY,
}


class SafetySupervisor(Node):
    def __init__(self) -> None:
        super().__init__("omni_safety_supervisor")
        self.declare_parameter("project_root", str(Path.cwd()))
        project_root = Path(self.get_parameter("project_root").value).resolve()
        paths = ProjectPaths(project_root)
        paths.create_all()
        system_config_path = project_root / "config" / "system.json"
        config = load_system_config(system_config_path)
        self.declare_parameter("simulation", False)
        self.declare_parameter("experiment_id", "")
        self._simulation = bool(self.get_parameter("simulation").value)
        experiment_id = str(self.get_parameter("experiment_id").value)
        if not experiment_id:
            experiment_id = (
                "onboard-"
                + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                + f"-{time.time_ns()}"
            )
        self._experiment = ExperimentLogger(
            paths["log_root"],
            experiment_id,
            {
                "component": "safety_supervisor",
                "simulation": self._simulation,
                "system_config_sha256": configuration_sha256(system_config_path),
            },
        )
        self._transition_count = 0
        self._last_state_name = SafetyState.NORMAL.value
        self._runtime = SafetyRuntime(config, time.monotonic_ns())
        self._flight_config = config.flight
        self._planning_config = config.planning
        self._abort_safe_distance_achieved = False
        self._last_event_ns = 0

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
        self._subscription = self.create_subscription(
            ThreatObservationArray,
            "/omni/perception/threats",
            self._on_threats,
            sensor_qos,
        )
        self.create_subscription(Odometry, "/omni/navigation/odometry", self._on_odometry, sensor_qos)
        self.create_subscription(PointCloud2, "/omni/navigation/map", self._on_map, sensor_qos)
        self.create_subscription(Bool, "/omni/planner/ready", self._on_planner_ready, sensor_qos)
        self.create_service(SetBool, "/omni/safety/authorize_recovery", self._authorize_recovery)
        self._publisher = self.create_publisher(
            SafetyStateMsg, "/omni/safety/state", state_qos
        )
        self._alert_publisher = self.create_publisher(
            String, "/omni/safety/alert", state_qos
        )
        self._timer = self.create_timer(1.0 / config.loops.risk_evaluation_hz, self._tick)

        # Missing or stale navigation input is unhealthy. No optimistic startup.
        self._last_odometry_ns: int | None = None
        self._last_map_ns: int | None = None
        self._last_planner_ns: int | None = None
        self._planner_reported_ready = False
        self._operator_recovery_authorized = False
        self._position_enu: tuple[float, float, float] | None = None
        self._speed_mps: float | None = None
        self._recovery_reference_enu: tuple[float, float, float] | None = None
        self._last_primary_risk = None
        # All metric person observations are retained for one remote freshness
        # window.  The planner must keep clearance from bystanders as well as
        # the primary risk track.
        self._people: dict[
            str,
            tuple[
                tuple[float, float, float],
                tuple[float, float, float],
                int,
                float,
            ],
        ] = {}
        self._perception_reject_ns = int(
            config.remote_perception.reject_after_ms * 1_000_000
        )

    def _on_odometry(self, message: Odometry) -> None:
        if message.header.frame_id != "map":
            self._last_odometry_ns = None
            self._position_enu = None
            self._speed_mps = None
            self.get_logger().warning(
                f"odometry frame must be 'map', got {message.header.frame_id!r}"
            )
            return
        position = message.pose.pose.position
        velocity = message.twist.twist.linear
        values = (
            float(position.x),
            float(position.y),
            float(position.z),
            float(velocity.x),
            float(velocity.y),
            float(velocity.z),
        )
        if not all(isfinite(value) for value in values):
            self._last_odometry_ns = None
            self._position_enu = None
            self._speed_mps = None
            self.get_logger().warning("rejected non-finite odometry")
            return
        stamp_ns = int(message.header.stamp.sec) * 1_000_000_000 + int(
            message.header.stamp.nanosec
        )
        ros_now_ns = self.get_clock().now().nanoseconds
        if stamp_ns <= 0 or stamp_ns > ros_now_ns:
            self._last_odometry_ns = None
            self._position_enu = None
            self._speed_mps = None
            self.get_logger().warning(
                "odometry needs a non-future sensor timestamp"
            )
            return
        self._last_odometry_ns = time.monotonic_ns() - (ros_now_ns - stamp_ns)
        self._position_enu = values[:3]
        self._speed_mps = sqrt(sum(value * value for value in values[3:]))

    def _on_map(self, message: PointCloud2) -> None:
        if message.header.frame_id != "map":
            self._last_map_ns = None
            self.get_logger().warning(
                f"point cloud frame must be 'map', got {message.header.frame_id!r}"
            )
            return
        stamp_ns = int(message.header.stamp.sec) * 1_000_000_000 + int(
            message.header.stamp.nanosec
        )
        ros_now_ns = self.get_clock().now().nanoseconds
        if stamp_ns <= 0 or stamp_ns > ros_now_ns:
            self._last_map_ns = None
            self.get_logger().warning(
                "point cloud needs a non-future sensor timestamp"
            )
            return
        self._last_map_ns = time.monotonic_ns() - (ros_now_ns - stamp_ns)

    def _on_planner_ready(self, message: Bool) -> None:
        self._last_planner_ns = time.monotonic_ns()
        self._planner_reported_ready = bool(message.data)

    def _authorize_recovery(self, request: SetBool.Request, response: SetBool.Response) -> SetBool.Response:
        self._operator_recovery_authorized = bool(request.data)
        response.success = True
        response.message = "recovery authorization updated"
        return response

    @staticmethod
    def _fresh(last_ns: int | None, now_ns: int, limit_ms: float) -> bool:
        if last_ns is None:
            return False
        age_ns = now_ns - last_ns
        return 0 <= age_ns <= int(limit_ms * 1_000_000)

    def _on_threats(self, message: ThreatObservationArray) -> None:
        if message.schema_version != message.SCHEMA_VERSION:
            self.get_logger().error("rejected perception result with unknown schema")
            return
        received_ns = time.monotonic_ns()
        if not message.threats:
            try:
                decision = self._runtime.ingest_empty_frame(
                    FrameStamp(
                        message.capture_id,
                        int(message.sequence),
                        int(message.capture_monotonic_ns),
                        received_ns,
                    )
                )
            except ValueError as error:
                self.get_logger().warning(f"rejected invalid empty frame: {error}")
                return
            if not decision.accepted:
                self.get_logger().warning(f"rejected empty perception frame: {decision.reason}")
            return
        for item in message.threats:
            if len(item.attribute_keys) != len(item.attribute_values):
                self.get_logger().warning("rejected threat with mismatched attributes")
                continue
            try:
                observation = ThreatObservation(
                    capture_id=message.capture_id,
                    sequence=int(message.sequence),
                    track_id=item.track_id,
                    capture_monotonic_ns=int(message.capture_monotonic_ns),
                    received_monotonic_ns=received_ns,
                    actions=ActionScores(
                        item.neutral,
                        item.carrying,
                        item.pointing_like,
                        item.aiming_like,
                        item.unknown,
                    ),
                    uav_alignment_probability=item.uav_alignment_probability,
                    object_association_probability=item.object_association_probability,
                    distance_m=item.distance_m,
                    track_confidence=item.track_confidence,
                    pose_confidence=item.pose_confidence,
                    uncertainty=item.uncertainty,
                    threat_azimuth_rad=item.threat_azimuth_rad,
                    threat_elevation_rad=item.threat_elevation_rad,
                    attributes=dict(zip(item.attribute_keys, item.attribute_values)),
                    threat_position_enu=(
                        (
                            item.threat_position_enu.x,
                            item.threat_position_enu.y,
                            item.threat_position_enu.z,
                        )
                        if item.threat_position_valid
                        else None
                    ),
                )
            except (TypeError, ValueError) as error:
                self.get_logger().warning(f"rejected invalid threat: {error}")
                continue
            result = self._runtime.ingest(observation)
            if not result.gate.accepted:
                self.get_logger().warning(f"rejected perception result: {result.gate.reason}")
            elif observation.threat_position_enu is not None:
                self._update_person_motion(observation)

    def _update_person_motion(self, observation: ThreatObservation) -> None:
        position = observation.threat_position_enu
        if position is None or not all(isfinite(value) for value in position):
            return
        velocity = (0.0, 0.0, 0.0)
        previous = self._people.get(observation.track_id)
        if previous is not None:
            previous_position, previous_velocity, previous_ns, _ = previous
            elapsed_s = (observation.capture_monotonic_ns - previous_ns) / 1e9
            if elapsed_s > 1e-3:
                estimate = tuple(
                    (current - old) / elapsed_s
                    for current, old in zip(position, previous_position)
                )
                speed = sqrt(sum(value * value for value in estimate))
                # Reject implausible jumps from depth or cross-camera ID errors;
                # preserving the prior estimate is safer than predicting from it.
                if speed <= 12.0:
                    velocity = tuple(
                        0.65 * old + 0.35 * new
                        for old, new in zip(previous_velocity, estimate)
                    )
        sigma_m = max(0.25, min(3.0, 0.25 + 2.0 * observation.uncertainty))
        self._people[observation.track_id] = (
            position,
            velocity,
            observation.capture_monotonic_ns,
            sigma_m,
        )

    def _tick(self) -> None:
        now_ns = time.monotonic_ns()
        odometry_healthy = self._fresh(
            self._last_odometry_ns, now_ns, self._flight_config.odometry_reject_after_ms
        )
        map_healthy = self._fresh(
            self._last_map_ns, now_ns, self._flight_config.map_reject_after_ms
        )
        planner_ready = self._planner_reported_ready and self._fresh(
            self._last_planner_ns,
            now_ns,
            self._flight_config.planner_heartbeat_reject_after_ms,
        )
        recovery_error = None
        if self._position_enu is not None and self._recovery_reference_enu is not None:
            recovery_error = sqrt(
                sum(
                    (value - reference) ** 2
                    for value, reference in zip(self._position_enu, self._recovery_reference_enu)
                )
            )
        if (
            recovery_error is not None
            and recovery_error
            >= 0.9 * self._planning_config.safe_distance_step_m
        ):
            self._abort_safe_distance_achieved = True
        context = SafetyInputs(
            risk=None,
            # Runtime replaces this trust-boundary field with its own link gate result.
            perception_freshness=PerceptionFreshness.MISSING,
            odometry_healthy=odometry_healthy,
            map_healthy=map_healthy,
            planner_ready=planner_ready,
            operator_recovery_authorized=self._operator_recovery_authorized,
            simulation=self._simulation,
            abort_safe_distance_achieved=self._abort_safe_distance_achieved,
            recovery_position_error_m=recovery_error,
            vehicle_settled=(
                self._speed_mps is not None
                and self._speed_mps <= self._flight_config.vehicle_settled_speed_mps
            ),
        )
        decision = self._runtime.step(now_ns, context)
        if decision.state.event is not None:
            if decision.state.event.current is SafetyState.ABORT:
                self._recovery_reference_enu = self._position_enu
                self._operator_recovery_authorized = False
                self._abort_safe_distance_achieved = False
            elif decision.state.event.current is SafetyState.NORMAL:
                self._recovery_reference_enu = None
                self._operator_recovery_authorized = False
                self._abort_safe_distance_achieved = False
            event = decision.state.event
            self._experiment.append(
                "safety_transition",
                event.monotonic_ns,
                {
                    "previous": event.previous.value,
                    "current": event.current.value,
                    "reason": event.reason,
                    "danger_score": event.danger_score,
                    "caution_score": event.caution_score,
                    "primary_track_id": (
                        decision.primary_risk.track_id
                        if decision.primary_risk is not None
                        else None
                    ),
                    "risk_components": (
                        dict(decision.primary_risk.components)
                        if decision.primary_risk is not None
                        else {}
                    ),
                    "odometry_healthy": odometry_healthy,
                    "map_healthy": map_healthy,
                    "planner_ready": planner_ready,
                    "position_enu": self._position_enu,
                    "tracked_people": len(self._people),
                },
            )
            self._transition_count += 1
            self._last_state_name = event.current.value
            alert = String()
            alert.data = json.dumps(
                {
                    "state": event.current.value,
                    "reason": event.reason,
                    "danger_score": event.danger_score,
                    "caution_score": event.caution_score,
                    "primary_track_id": (
                        decision.primary_risk.track_id
                        if decision.primary_risk is not None
                        else None
                    ),
                    "monotonic_ns": event.monotonic_ns,
                },
                separators=(",", ":"),
                sort_keys=True,
            )
            self._alert_publisher.publish(alert)
        output = SafetyStateMsg()
        output.header.stamp = self.get_clock().now().to_msg()
        output.state = STATE_CODES[decision.state.state]
        output.state_name = decision.state.state.value
        output.behavior = decision.state.behavior
        output.reason = decision.state.reason
        if decision.primary_risk is not None:
            risk = decision.primary_risk
            self._last_primary_risk = risk
        elif decision.state.state is SafetyState.ABORT:
            risk = self._last_primary_risk
        else:
            risk = None
        if risk is not None:
            output.primary_track_id = risk.track_id
            output.danger_score = risk.danger_score
            output.caution_score = risk.caution_score
            output.observation_age_ms = risk.observation_age_ms
            output.threat_azimuth_rad = risk.threat_azimuth_rad
            output.threat_elevation_rad = risk.threat_elevation_rad
            output.threat_distance_m = risk.distance_m
            output.threat_valid = True
            if risk.threat_position_enu is not None:
                output.threat_position_enu.x = risk.threat_position_enu[0]
                output.threat_position_enu.y = risk.threat_position_enu[1]
                output.threat_position_enu.z = risk.threat_position_enu[2]
                output.threat_position_valid = True
        if self._recovery_reference_enu is not None:
            output.recovery_reference_enu.x = self._recovery_reference_enu[0]
            output.recovery_reference_enu.y = self._recovery_reference_enu[1]
            output.recovery_reference_enu.z = self._recovery_reference_enu[2]
            output.recovery_reference_valid = True
        expired_people = [
            track_id
            for track_id, (_position, _velocity, observed_ns, _sigma) in self._people.items()
            if now_ns - observed_ns > self._perception_reject_ns
            or observed_ns > now_ns
        ]
        for track_id in expired_people:
            del self._people[track_id]
        for track_id in sorted(self._people):
            position, velocity, observed_ns, sigma_m = self._people[track_id]
            output.person_track_ids.append(track_id)
            output.person_positions_enu.append(Point(x=position[0], y=position[1], z=position[2]))
            output.person_velocities_enu.append(Vector3(x=velocity[0], y=velocity[1], z=velocity[2]))
            output.person_observed_monotonic_ns.append(observed_ns)
            output.person_position_sigma_m.append(sigma_m)
        if decision.state.event is not None:
            self._last_event_ns = decision.state.event.monotonic_ns
        output.transition_monotonic_ns = self._last_event_ns
        self._publisher.publish(output)

    def destroy_node(self) -> None:
        self._experiment.write_summary(
            {
                "transition_count": self._transition_count,
                "last_state": self._last_state_name,
            }
        )
        super().destroy_node()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = SafetySupervisor()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
