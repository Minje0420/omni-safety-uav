from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, nan

from .config import FlightConfig
from .geometry import enu_to_ned
from .models import SafetyState
from .ports import Position3D


@dataclass(frozen=True)
class VehicleEstimate:
    sample_monotonic_ns: int
    position_enu: Position3D
    velocity_enu: Position3D
    quality: int


@dataclass(frozen=True)
class ValidatedSafetySetpoint:
    candidate_id: str
    generated_monotonic_ns: int
    valid_until_monotonic_ns: int
    position_enu: Position3D
    velocity_enu: Position3D
    minimum_obstacle_distance_m: float
    minimum_person_distance_m: float
    dynamic_collision_probability: float
    moves_toward_threat: bool


@dataclass(frozen=True)
class Px4TrajectorySetpoint:
    timestamp_us: int
    position_ned: Position3D
    velocity_ned: Position3D
    yaw_ned: float


@dataclass(frozen=True)
class FlightGuardDecision:
    action: str
    reason: str
    setpoint: Px4TrajectorySetpoint | None
    publish_offboard_heartbeat: bool


class FlightCommandGuard:
    """Last onboard check before translating safety intent into PX4 NED."""

    def __init__(self, config: FlightConfig):
        self._config = config

    def decide(
        self,
        *,
        now_ns: int,
        state: SafetyState,
        offboard_enabled: bool,
        estimate: VehicleEstimate | None,
        offboard_authorized: bool = False,
        mission_setpoint: ValidatedSafetySetpoint | None = None,
        safety_setpoint: ValidatedSafetySetpoint | None = None,
    ) -> FlightGuardDecision:
        if not offboard_enabled and not offboard_authorized:
            return FlightGuardDecision(
                "NO_PUBLISH", "px4_not_in_offboard", None, False
            )
        if estimate is None:
            return FlightGuardDecision(
                "FAILSAFE_RELEASE", "missing_vehicle_odometry", None, False
            )
        odometry_age_ms = (now_ns - estimate.sample_monotonic_ns) / 1_000_000.0
        if odometry_age_ms < 0.0 or odometry_age_ms > self._config.odometry_reject_after_ms:
            return FlightGuardDecision(
                "FAILSAFE_RELEASE", "stale_vehicle_odometry", None, False
            )
        if estimate.quality < 0:
            return FlightGuardDecision(
                "FAILSAFE_RELEASE", "invalid_vehicle_odometry", None, False
            )
        if not offboard_enabled:
            return FlightGuardDecision(
                "PUBLISH_HEARTBEAT",
                "operator_authorized_offboard_prestream",
                None,
                True,
            )

        if state is SafetyState.NORMAL:
            invalid_reason = self._invalid_setpoint_reason(now_ns, mission_setpoint)
            if invalid_reason is not None:
                return self._hold(now_ns, estimate, f"mission_{invalid_reason}")
            assert mission_setpoint is not None
            return self._publish(now_ns, mission_setpoint, "validated_mission_setpoint")

        if state is SafetyState.CAUTION:
            return self._hold(now_ns, estimate, "caution_hold")

        invalid_reason = self._invalid_setpoint_reason(now_ns, safety_setpoint)
        if invalid_reason is not None:
            return self._hold(now_ns, estimate, invalid_reason)
        assert safety_setpoint is not None
        return self._publish(now_ns, safety_setpoint, "validated_safety_setpoint")

    @staticmethod
    def _publish(
        now_ns: int,
        setpoint: ValidatedSafetySetpoint,
        reason: str,
    ) -> FlightGuardDecision:
        return FlightGuardDecision(
            action="PUBLISH_TRAJECTORY",
            reason=reason,
            setpoint=Px4TrajectorySetpoint(
                timestamp_us=now_ns // 1_000,
                position_ned=enu_to_ned(setpoint.position_enu),
                velocity_ned=enu_to_ned(setpoint.velocity_enu),
                yaw_ned=nan,
            ),
            publish_offboard_heartbeat=True,
        )

    def _invalid_setpoint_reason(
        self,
        now_ns: int,
        setpoint: ValidatedSafetySetpoint | None,
    ) -> str | None:
        if setpoint is None:
            return "missing_setpoint"
        if now_ns < setpoint.generated_monotonic_ns:
            return "future_safety_setpoint"
        if now_ns > setpoint.valid_until_monotonic_ns:
            return "expired_safety_setpoint"
        age_ms = (now_ns - setpoint.generated_monotonic_ns) / 1_000_000.0
        if age_ms > self._config.safety_setpoint_reject_after_ms:
            return "stale_safety_setpoint"
        if setpoint.minimum_obstacle_distance_m < self._config.minimum_obstacle_distance_m:
            return "obstacle_clearance_violation"
        if setpoint.minimum_person_distance_m < self._config.minimum_person_distance_m:
            return "person_clearance_violation"
        if setpoint.dynamic_collision_probability > 0.05:
            return "dynamic_collision_risk"
        if setpoint.moves_toward_threat:
            return "toward_threat_motion_rejected"
        values = (
            setpoint.position_enu.x,
            setpoint.position_enu.y,
            setpoint.position_enu.z,
            setpoint.velocity_enu.x,
            setpoint.velocity_enu.y,
            setpoint.velocity_enu.z,
        )
        if not all(isfinite(value) for value in values):
            return "non_finite_safety_setpoint"
        return None

    @staticmethod
    def _hold(
        now_ns: int, estimate: VehicleEstimate, reason: str
    ) -> FlightGuardDecision:
        return FlightGuardDecision(
            action="PUBLISH_HOLD",
            reason=reason,
            setpoint=Px4TrajectorySetpoint(
                timestamp_us=now_ns // 1_000,
                position_ned=enu_to_ned(estimate.position_enu),
                velocity_ned=Position3D(0.0, 0.0, 0.0),
                yaw_ned=nan,
            ),
            publish_offboard_heartbeat=True,
        )
