from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LoopConfig:
    base_control_hz: float
    detection_normal_hz: float
    detection_candidate_hz: float
    detection_threat_hz: float
    avoidance_hz: float
    risk_evaluation_hz: float

    @property
    def detection_hz(self) -> float:
        """Compatibility alias for the maximum perception rate."""

        return self.detection_threat_hz


@dataclass(frozen=True)
class RemotePerceptionConfig:
    target_one_way_ms: float
    target_end_to_end_ms: float
    dispatch_reject_after_ms: float
    degraded_after_ms: float
    reject_after_ms: float
    heartbeat_warn_after_ms: float
    heartbeat_lost_after_ms: float
    max_reorder_window: int


@dataclass(frozen=True)
class RiskWeights:
    action: float
    alignment: float
    object_association: float
    proximity: float
    observation_quality: float


@dataclass(frozen=True)
class RiskConfig:
    caution_enter: float
    caution_exit: float
    abort_enter: float
    abort_action_floor: float
    abort_alignment_floor: float
    abort_association_floor: float
    caution_hold_ms: float
    abort_hold_ms: float
    normal_clear_hold_ms: float
    recovery_clear_hold_ms: float
    min_distance_m: float
    influence_distance_m: float
    weights: RiskWeights


@dataclass(frozen=True)
class FlightConfig:
    minimum_person_distance_m: float
    minimum_obstacle_distance_m: float
    recovery_position_tolerance_m: float
    recovery_settle_ms: float
    odometry_reject_after_ms: float
    map_reject_after_ms: float
    planner_heartbeat_reject_after_ms: float
    safety_setpoint_reject_after_ms: float
    maximum_position_variance_m2: float
    maximum_velocity_variance_m2ps2: float
    vehicle_settled_speed_mps: float
    real_flight_requires_operator_recovery: bool
    publish_setpoints_only_in_offboard: bool


@dataclass(frozen=True)
class VehicleConfig:
    profile_id: str
    flight_test_calibrated: bool
    maximum_speed_mps: float
    maximum_acceleration_mps2: float
    maximum_braking_deceleration_mps2: float
    maximum_jerk_mps3: float
    control_response_latency_ms: float
    collision_radius_m: float
    position_uncertainty_sigma_m: float
    tracking_error_p99_m: float


@dataclass(frozen=True)
class MappingConfig:
    target_local_map_hz: float
    maximum_sensor_to_map_latency_ms: float
    planning_compute_budget_ms: float
    command_transport_budget_ms: float
    registration_uncertainty_m: float
    latency_percentile: float
    unknown_is_occupied: bool
    monocular_feature_count: int
    monocular_minimum_tracked_features: int
    monocular_minimum_baseline_m: float
    monocular_minimum_parallax_deg: float
    monocular_maximum_ray_gap_m: float
    monocular_minimum_range_m: float
    monocular_maximum_range_m: float
    monocular_maximum_keyframe_age_ms: float
    monocular_maximum_pose_bracket_ms: float
    rolling_map_radius_m: float
    free_space_timeout_ms: float
    occupied_space_timeout_ms: float


@dataclass(frozen=True)
class PlanningConfig:
    safe_distance_step_m: float
    trajectory_duration_s: float
    trajectory_points: int
    maximum_speed_mps: float
    maximum_acceleration_mps2: float
    maximum_jerk_mps3: float
    maximum_trajectory_age_ms: float
    command_lookahead_s: float
    escape_candidate_count: int
    escape_chunk_commit_s: float
    recovery_chunk_commit_s: float
    escape_transverse_radius_m: float
    escape_vertical_radius_m: float
    escape_route_hz: float
    escape_route_search_radius_m: float
    escape_route_minimum_gain_m: float
    escape_route_waypoint_lookahead_m: float
    escape_route_random_radius_m: float
    escape_route_maximum_expansions: int
    maximum_map_points: int
    voxel_size_m: float
    geofence_min_enu: tuple[float, float, float]
    geofence_max_enu: tuple[float, float, float]


@dataclass(frozen=True)
class SystemConfig:
    loops: LoopConfig
    remote_perception: RemotePerceptionConfig
    risk: RiskConfig
    flight: FlightConfig
    vehicle: VehicleConfig
    mapping: MappingConfig
    planning: PlanningConfig


def _require_positive(section: str, values: dict[str, float]) -> None:
    for name, value in values.items():
        if value <= 0:
            raise ValueError(f"{section}.{name} must be positive")


def _load_vehicle_config(system_path: Path, reference: object) -> VehicleConfig:
    if not isinstance(reference, str) or not reference:
        raise ValueError("vehicle_profile must be a non-empty relative path")
    relative = Path(reference)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("vehicle_profile must stay inside the config directory")
    config_root = system_path.parent.resolve()
    profile_path = (config_root / relative).resolve()
    if not profile_path.is_relative_to(config_root):
        raise ValueError("vehicle_profile must stay inside the config directory")
    raw: dict[str, Any] = json.loads(profile_path.read_text(encoding="utf-8"))
    if raw.pop("schema_version", None) != 1:
        raise ValueError("unsupported vehicle profile schema")
    numeric_fields = (
        "maximum_speed_mps",
        "maximum_acceleration_mps2",
        "maximum_braking_deceleration_mps2",
        "maximum_jerk_mps3",
        "control_response_latency_ms",
        "collision_radius_m",
        "position_uncertainty_sigma_m",
        "tracking_error_p99_m",
    )
    missing = [
        name
        for name in numeric_fields
        if isinstance(raw.get(name), bool)
        or not isinstance(raw.get(name), (int, float))
    ]
    if missing:
        raise ValueError(
            "vehicle profile has unmeasured numeric fields: " + ", ".join(missing)
        )
    vehicle = VehicleConfig(**raw)
    if not vehicle.profile_id:
        raise ValueError("vehicle profile ID cannot be empty")
    _require_positive(
        "vehicle",
        {
            name: value
            for name, value in vars(vehicle).items()
            if name not in ("profile_id", "flight_test_calibrated")
        },
    )
    return vehicle


def load_system_config(path: str | Path) -> SystemConfig:
    system_path = Path(path).resolve()
    raw: dict[str, Any] = json.loads(system_path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != 1:
        raise ValueError("unsupported system configuration schema")

    vehicle = _load_vehicle_config(system_path, raw["vehicle_profile"])
    loops = LoopConfig(**raw["loops"])
    remote = RemotePerceptionConfig(**raw["remote_perception"])
    risk_raw = dict(raw["risk"])
    weights = RiskWeights(**risk_raw.pop("weights"))
    risk = RiskConfig(weights=weights, **risk_raw)
    flight = FlightConfig(**raw["flight"])
    mapping = MappingConfig(**raw["mapping"])
    planning_raw = dict(raw["planning"])
    for name in (
        "maximum_speed_mps",
        "maximum_acceleration_mps2",
        "maximum_jerk_mps3",
    ):
        if name in planning_raw:
            raise ValueError(f"planning.{name} must come from the vehicle profile")
        planning_raw[name] = getattr(vehicle, name)
    planning = PlanningConfig(
        geofence_min_enu=tuple(planning_raw.pop("geofence_min_enu")),
        geofence_max_enu=tuple(planning_raw.pop("geofence_max_enu")),
        **planning_raw,
    )

    _require_positive("loops", vars(loops))
    if not (
        loops.detection_normal_hz
        < loops.detection_candidate_hz
        < loops.detection_threat_hz
        <= loops.base_control_hz
    ):
        raise ValueError(
            "adaptive detection rates must satisfy normal < candidate < threat <= base"
        )
    _require_positive(
        "remote_perception",
        {
            name: value
            for name, value in vars(remote).items()
            if name != "max_reorder_window"
        },
    )
    if not remote.target_end_to_end_ms < remote.degraded_after_ms < remote.reject_after_ms:
        raise ValueError("remote freshness thresholds must be strictly increasing")
    if remote.max_reorder_window < 0:
        raise ValueError("max_reorder_window cannot be negative")
    if abs(sum(vars(weights).values()) - 1.0) > 1e-6:
        raise ValueError("risk weights must sum to 1")
    if not 0.0 <= risk.caution_exit < risk.caution_enter < risk.abort_enter <= 1.0:
        raise ValueError("risk thresholds are not ordered")
    for name in (
        "abort_action_floor",
        "abort_alignment_floor",
        "abort_association_floor",
    ):
        value = getattr(risk, name)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"risk.{name} must be in [0, 1]")
    if risk.min_distance_m >= risk.influence_distance_m:
        raise ValueError("min_distance_m must be below influence_distance_m")
    _require_positive(
        "flight",
        {
            name: value
            for name, value in vars(flight).items()
            if not isinstance(value, bool)
        },
    )
    _require_positive(
        "mapping",
        {
            name: value
            for name, value in vars(mapping).items()
            if name not in ("latency_percentile", "unknown_is_occupied")
        },
    )
    if not 0.0 < mapping.latency_percentile < 1.0:
        raise ValueError("mapping.latency_percentile must be between zero and one")
    for name in ("monocular_feature_count", "monocular_minimum_tracked_features"):
        value = getattr(mapping, name)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"mapping.{name} must be an integer")
    if mapping.monocular_minimum_tracked_features >= mapping.monocular_feature_count:
        raise ValueError("minimum tracked features must be below feature count")
    if mapping.monocular_minimum_range_m >= mapping.monocular_maximum_range_m:
        raise ValueError("monocular mapping range bounds are not ordered")
    if mapping.free_space_timeout_ms > mapping.occupied_space_timeout_ms:
        raise ValueError("free space cannot outlive occupied evidence")
    if mapping.target_local_map_hz > loops.base_control_hz:
        raise ValueError("local map rate cannot exceed the base control rate")
    if mapping.maximum_sensor_to_map_latency_ms > flight.map_reject_after_ms:
        raise ValueError("map rejection age must cover the sensor-to-map budget")
    _require_positive(
        "planning",
        {
            "safe_distance_step_m": planning.safe_distance_step_m,
            "trajectory_duration_s": planning.trajectory_duration_s,
            "trajectory_points": planning.trajectory_points,
            "maximum_speed_mps": planning.maximum_speed_mps,
            "maximum_acceleration_mps2": planning.maximum_acceleration_mps2,
            "maximum_jerk_mps3": planning.maximum_jerk_mps3,
            "maximum_trajectory_age_ms": planning.maximum_trajectory_age_ms,
            "command_lookahead_s": planning.command_lookahead_s,
            "escape_candidate_count": planning.escape_candidate_count,
            "escape_chunk_commit_s": planning.escape_chunk_commit_s,
            "recovery_chunk_commit_s": planning.recovery_chunk_commit_s,
            "escape_transverse_radius_m": planning.escape_transverse_radius_m,
            "escape_vertical_radius_m": planning.escape_vertical_radius_m,
            "escape_route_hz": planning.escape_route_hz,
            "escape_route_search_radius_m": planning.escape_route_search_radius_m,
            "escape_route_minimum_gain_m": planning.escape_route_minimum_gain_m,
            "escape_route_waypoint_lookahead_m": planning.escape_route_waypoint_lookahead_m,
            "escape_route_random_radius_m": planning.escape_route_random_radius_m,
            "escape_route_maximum_expansions": planning.escape_route_maximum_expansions,
            "maximum_map_points": planning.maximum_map_points,
            "voxel_size_m": planning.voxel_size_m,
        },
    )
    if planning.trajectory_points < 2:
        raise ValueError("planning.trajectory_points must be at least 2")
    for name in (
        "trajectory_points",
        "escape_candidate_count",
        "escape_route_maximum_expansions",
        "maximum_map_points",
    ):
        value = getattr(planning, name)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"planning.{name} must be an integer")
    if (
        max(
            planning.escape_chunk_commit_s,
            planning.recovery_chunk_commit_s,
        )
        * 1000.0
        >= planning.maximum_trajectory_age_ms
    ):
        raise ValueError("chunk commits must be shorter than trajectory freshness")
    if planning.escape_route_hz > loops.avoidance_hz:
        raise ValueError("escape route rate cannot exceed avoidance planning rate")
    if planning.escape_route_waypoint_lookahead_m > planning.escape_route_search_radius_m:
        raise ValueError("escape route lookahead cannot exceed its search radius")
    if planning.escape_route_search_radius_m > mapping.rolling_map_radius_m:
        raise ValueError("escape route search cannot exceed rolling map radius")
    if len(planning.geofence_min_enu) != 3 or len(planning.geofence_max_enu) != 3:
        raise ValueError("planning geofence bounds must contain three coordinates")
    if any(
        lower >= upper
        for lower, upper in zip(planning.geofence_min_enu, planning.geofence_max_enu)
    ):
        raise ValueError("planning geofence minimum must be below maximum")
    return SystemConfig(
        loops=loops,
        remote_perception=remote,
        risk=risk,
        flight=flight,
        vehicle=vehicle,
        mapping=mapping,
        planning=planning,
    )
