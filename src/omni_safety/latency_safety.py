from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

from .config import FlightConfig, MappingConfig, PlanningConfig, VehicleConfig


@dataclass(frozen=True)
class LatencySafetyEnvelope:
    total_latency_s: float
    speed_at_execution_mps: float
    distance_during_latency_m: float
    braking_distance_m: float
    fixed_clearance_m: float
    required_obstacle_distance_m: float


def _accelerated_distance(
    speed_mps: float,
    acceleration_mps2: float,
    maximum_speed_mps: float,
    duration_s: float,
) -> tuple[float, float]:
    time_to_limit = max(0.0, (maximum_speed_mps - speed_mps) / acceleration_mps2)
    accelerating_s = min(duration_s, time_to_limit)
    distance = (
        speed_mps * accelerating_s
        + 0.5 * acceleration_mps2 * accelerating_s**2
        + maximum_speed_mps * (duration_s - accelerating_s)
    )
    final_speed = min(
        maximum_speed_mps, speed_mps + acceleration_mps2 * duration_s
    )
    return distance, final_speed


def estimate_latency_safety_envelope(
    *,
    vehicle: VehicleConfig,
    mapping: MappingConfig,
    flight: FlightConfig,
    planning: PlanningConfig,
    current_speed_mps: float,
    uncertainty_sigma_multiplier: float = 3.0,
) -> LatencySafetyEnvelope:
    """Conservative preflight sizing for perception-to-actuation latency.

    The runtime planner must still propagate the full vector state and validate
    the swept vehicle volume. This scalar envelope exposes configurations whose
    sensing range or obstacle clearance cannot cover latency plus braking.
    """

    if not 0.0 <= current_speed_mps <= vehicle.maximum_speed_mps:
        raise ValueError("current speed must be inside the active vehicle profile")
    if uncertainty_sigma_multiplier <= 0.0:
        raise ValueError("uncertainty sigma multiplier must be positive")
    total_latency_s = (
        mapping.maximum_sensor_to_map_latency_ms
        + mapping.planning_compute_budget_ms
        + mapping.command_transport_budget_ms
        + vehicle.control_response_latency_ms
    ) / 1000.0
    latency_distance, execution_speed = _accelerated_distance(
        current_speed_mps,
        vehicle.maximum_acceleration_mps2,
        vehicle.maximum_speed_mps,
        total_latency_s,
    )
    braking_distance = execution_speed**2 / (
        2.0 * vehicle.maximum_braking_deceleration_mps2
    )
    voxel_half_diagonal = sqrt(3.0) * planning.voxel_size_m / 2.0
    fixed_clearance = max(
        flight.minimum_obstacle_distance_m,
        vehicle.collision_radius_m
        + uncertainty_sigma_multiplier * vehicle.position_uncertainty_sigma_m
        + vehicle.tracking_error_p99_m
        + mapping.registration_uncertainty_m
        + voxel_half_diagonal
    )
    return LatencySafetyEnvelope(
        total_latency_s=total_latency_s,
        speed_at_execution_mps=execution_speed,
        distance_during_latency_m=latency_distance,
        braking_distance_m=braking_distance,
        fixed_clearance_m=fixed_clearance,
        required_obstacle_distance_m=(
            fixed_clearance + latency_distance + braking_distance
        ),
    )
