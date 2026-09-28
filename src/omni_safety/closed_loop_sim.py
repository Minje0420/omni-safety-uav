from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import atan2, hypot, isfinite, sqrt
from typing import Protocol, Sequence

from .config import SystemConfig
from .indoor_route import IndoorEscapeRoutePlanner
from .models import ActionScores, PerceptionFreshness, SafetyState, ThreatObservation
from .ports import Position3D
from .runtime import SafetyRuntime
from .safety_planner import SafetyTrajectorySampler, validated_setpoint_from_trajectory
from .state_machine import SafetyInputs
from .trajectory_validation import DynamicPerson, SpatialHashMap


def _distance(first: Position3D, second: Position3D) -> float:
    return sqrt(
        (first.x - second.x) ** 2
        + (first.y - second.y) ** 2
        + (first.z - second.z) ** 2
    )


def _synthetic_known_free_volume(
    config: SystemConfig, center: Position3D
) -> tuple[Position3D, ...]:
    """Dense certified-free volume used by the deterministic indoor harness."""

    voxel = config.planning.voxel_size_m
    horizontal_radius = min(
        config.mapping.rolling_map_radius_m + config.planning.safe_distance_step_m,
        16.0,
    )
    minimum_x = int((center.x - horizontal_radius) // voxel)
    maximum_x = int((center.x + horizontal_radius) // voxel)
    minimum_y = int((center.y - horizontal_radius) // voxel)
    maximum_y = int((center.y + horizontal_radius) // voxel)
    minimum_z = max(
        int(config.planning.geofence_min_enu[2] // voxel),
        int((center.z - 1.0) // voxel),
    )
    maximum_z = min(
        int(config.planning.geofence_max_enu[2] // voxel),
        int((center.z + 1.0) // voxel),
    )
    half = voxel / 2.0
    return tuple(
        Position3D(
            x_index * voxel + half,
            y_index * voxel + half,
            z_index * voxel + half,
        )
        for z_index in range(minimum_z, maximum_z + 1)
        for y_index in range(minimum_y, maximum_y + 1)
        for x_index in range(minimum_x, maximum_x + 1)
    )


class SimulationWorld(Protocol):
    """Optional physics-world adapter used by the deterministic safety loop."""

    name: str
    collision_count: int

    def reset(
        self,
        uav_position: Position3D,
        threat_position: Position3D,
        obstacles: Sequence[Position3D],
    ) -> None: ...

    def advance(self, commanded_position: Position3D) -> Position3D: ...


@dataclass(frozen=True)
class SimulationSample:
    time_s: float
    state: SafetyState
    behavior: str
    position_enu: Position3D
    speed_mps: float
    map_healthy: bool
    detection_dispatched: bool
    detection_rate_hz: float


@dataclass(frozen=True)
class ClosedLoopResult:
    samples: tuple[SimulationSample, ...]
    transitions: tuple[tuple[float, SafetyState, SafetyState, str], ...]
    reference_enu: Position3D | None
    threat_position_enu: Position3D
    obstacles: tuple[Position3D, ...]
    simulator_name: str = "deterministic"
    physics_collision_count: int = 0
    planner_diagnostics: tuple[tuple[str, int], ...] = ()

    @property
    def states_seen(self) -> tuple[SafetyState, ...]:
        return tuple(dict.fromkeys(sample.state for sample in self.samples))


def simulate_closed_loop(
    config: SystemConfig,
    *,
    duration_s: float = 30.0,
    threat_active_until_s: float = 3.0,
    map_outages: Sequence[tuple[float, float]] = (),
    remote_dropout_after_s: float | None = None,
    obstacles: Sequence[Position3D] = (),
    world: SimulationWorld | None = None,
    maneuver_seed: int = 20260915,
    initial_position_enu: Position3D = Position3D(0.0, 0.0, 2.0),
    initial_velocity_enu: Position3D = Position3D(0.0, 0.0, 0.0),
    threat_position_enu: Position3D = Position3D(10.0, 0.0, 2.0),
    map_age_s: float = 0.0,
) -> ClosedLoopResult:
    """Run the safety loop, optionally mirroring motion into a physics world.

    The explicit initial state, threat coordinate, map age and maneuver seed
    make this harness suitable for reproducible Monte Carlo safety trials.  A
    trial with a map older than the configured rejection threshold fails
    closed instead of silently treating stale geometry as current.
    """

    numeric_values = (
        initial_position_enu.x,
        initial_position_enu.y,
        initial_position_enu.z,
        initial_velocity_enu.x,
        initial_velocity_enu.y,
        initial_velocity_enu.z,
        threat_position_enu.x,
        threat_position_enu.y,
        threat_position_enu.z,
        map_age_s,
    )
    if not all(isfinite(value) for value in numeric_values) or map_age_s < 0.0:
        raise ValueError("simulation initial state and map age must be finite")
    initial_speed = sqrt(
        initial_velocity_enu.x**2
        + initial_velocity_enu.y**2
        + initial_velocity_enu.z**2
    )
    if initial_speed > config.vehicle.maximum_speed_mps + 1e-9:
        raise ValueError("initial velocity exceeds the selected vehicle profile")

    base_dt_s = 1.0 / config.loops.base_control_hz
    total_steps = int(duration_s / base_dt_s) + 1
    runtime = SafetyRuntime(config, 0)
    sampler = SafetyTrajectorySampler(
        config.planning, config.flight, config.vehicle, config.mapping
    )
    position = initial_position_enu
    static_map = SpatialHashMap(
        obstacles,
        config.planning.voxel_size_m,
        known_free_points=_synthetic_known_free_volume(config, position),
        enforce_known_free=True,
    )
    route_planner = IndoorEscapeRoutePlanner(
        config.planning, config.flight, config.vehicle, config.mapping
    )
    threat_position = threat_position_enu
    command_target = position
    command_velocity = Position3D(0.0, 0.0, 0.0)
    speed = initial_speed
    velocity = initial_velocity_enu
    acceleration = Position3D(0.0, 0.0, 0.0)
    active_abort_raw = None
    abort_chunk_started_ns: int | None = None
    abort_chunk_index = 0
    escape_route = None
    last_escape_route_ns: int | None = None
    active_recovery_raw = None
    recovery_chunk_started_ns: int | None = None
    recovery_route = None
    last_recovery_route_ns: int | None = None
    sequence = 0
    reference: Position3D | None = None
    abort_safe_distance_achieved = False
    samples = []
    transitions = []
    planner_diagnostics: Counter[str] = Counter()
    if world is not None:
        world.reset(position, threat_position, obstacles)
    for step in range(total_steps):
        now_s = step * base_dt_s
        now_ns = int(now_s * 1_000_000_000)
        remote_available = (
            remote_dropout_after_s is None or now_s < remote_dropout_after_s
        )
        active = now_s < threat_active_until_s
        map_healthy = (
            map_age_s <= config.flight.map_reject_after_ms / 1000.0
            and not any(start <= now_s < end for start, end in map_outages)
        )
        recovery_error = _distance(position, reference) if reference is not None else None
        if (
            recovery_error is not None
            and recovery_error >= 0.9 * config.planning.safe_distance_step_m
        ):
            abort_safe_distance_achieved = True
        decision = runtime.step(
            now_ns,
            SafetyInputs(
                risk=None,
                perception_freshness=PerceptionFreshness.MISSING,
                odometry_healthy=True,
                map_healthy=map_healthy,
                planner_ready=map_healthy,
                simulation=True,
                abort_safe_distance_achieved=abort_safe_distance_achieved,
                recovery_position_error_m=recovery_error,
                vehicle_settled=speed <= config.flight.vehicle_settled_speed_mps,
            ),
        )
        dispatched = decision.tasks.detection_dispatch
        if dispatched and remote_available:
            sequence += 1
            delta_x = threat_position.x - position.x
            delta_y = threat_position.y - position.y
            delta_z = threat_position.z - position.z
            distance = sqrt(delta_x**2 + delta_y**2 + delta_z**2)
            runtime.ingest(
                ThreatObservation(
                    capture_id=f"sim-{sequence}",
                    sequence=sequence,
                    track_id="person-1",
                    capture_monotonic_ns=now_ns,
                    received_monotonic_ns=now_ns,
                    actions=(
                        ActionScores(0.01, 0.01, 0.02, 0.95, 0.01)
                        if active
                        else ActionScores(0.96, 0.01, 0.01, 0.01, 0.01)
                    ),
                    uav_alignment_probability=0.95 if active else 0.0,
                    object_association_probability=0.95 if active else 0.0,
                    distance_m=distance,
                    track_confidence=0.95,
                    pose_confidence=0.95,
                    uncertainty=0.05,
                    threat_azimuth_rad=atan2(delta_y, delta_x),
                    threat_elevation_rad=atan2(delta_z, hypot(delta_x, delta_y)),
                    threat_position_enu=(
                        threat_position.x,
                        threat_position.y,
                        threat_position.z,
                    ),
                )
            )
        event = decision.state.event
        if event is not None:
            transitions.append((now_s, event.previous, event.current, event.reason))
            if event.current is SafetyState.ABORT and reference is None:
                reference = position
                abort_safe_distance_achieved = False
                active_abort_raw = None
                abort_chunk_started_ns = None
                abort_chunk_index = 0
                escape_route = None
                last_escape_route_ns = None
            if event.current is SafetyState.RECOVERY:
                active_recovery_raw = None
                recovery_chunk_started_ns = None
                recovery_route = None
                last_recovery_route_ns = None
            elif event.previous is SafetyState.RECOVERY:
                active_recovery_raw = None
                recovery_chunk_started_ns = None
            if event.current is SafetyState.NORMAL:
                command_target = position
                command_velocity = Position3D(0.0, 0.0, 0.0)
                active_abort_raw = None

        recovery_terminal_capture = bool(
            decision.state.behavior == "RETURN_REFERENCE"
            and recovery_error is not None
            and recovery_error <= config.flight.recovery_position_tolerance_m
            and speed <= config.flight.vehicle_settled_speed_mps
        )
        if recovery_terminal_capture:
            # Do not launch another recovery chunk after entering the capture
            # envelope at low speed.  Holding the measured position lets the
            # state machine observe the configured continuous settle time
            # instead of a receding-horizon replan pulling the vehicle out of
            # the envelope again.
            command_target = position
            command_velocity = Position3D(0.0, 0.0, 0.0)
            active_recovery_raw = None
            recovery_chunk_started_ns = None
        elif decision.state.behavior in ("HOLD_AND_ALERT", "FAILSAFE_HOLD"):
            command_target = position
            command_velocity = Position3D(0.0, 0.0, 0.0)
        elif decision.tasks.avoidance_planning and map_healthy:
            people = (
                DynamicPerson(
                    "person-1",
                    threat_position,
                    Position3D(0.0, 0.0, 0.0),
                    now_ns,
                    0.75,
                ),
            )
            trajectories = ()
            threat_for_validation = None
            selected = None
            elapsed_s = 0.0
            if decision.state.behavior == "SAFE_DISTANCE" and reference is not None:
                azimuth = atan2(
                    threat_position.y - reference.y,
                    threat_position.x - reference.x,
                )
                threat_for_validation = threat_position
                route_period_ns = int(
                    1_000_000_000 / config.planning.escape_route_hz
                )
                if (
                    last_escape_route_ns is None
                    or now_ns - last_escape_route_ns >= route_period_ns
                ):
                    escape_route = route_planner.plan(
                        current=position,
                        threat_position_enu=threat_position,
                        current_velocity_enu=velocity,
                        static_map=static_map,
                        map_age_s=map_age_s,
                        generated_ns=now_ns,
                    )
                    planner_diagnostics[
                        "abort_route_available"
                        if escape_route is not None
                        else "abort_route_missing"
                    ] += 1
                    last_escape_route_ns = now_ns
                elapsed_s = (
                    (now_ns - abort_chunk_started_ns) / 1e9
                    if abort_chunk_started_ns is not None
                    else 0.0
                )
                if (
                    active_abort_raw is not None
                    and elapsed_s < config.planning.escape_chunk_commit_s
                ):
                    selected, validations = sampler.validate_and_select(
                        (active_abort_raw,),
                        now_ns=now_ns,
                        static_map=static_map,
                        people=people,
                        threat_position_enu=threat_for_validation,
                        map_age_s=map_age_s,
                    )
                    for validation in validations:
                        if not validation.accepted:
                            planner_diagnostics[
                                f"abort_active_rejected:{validation.reason}"
                            ] += 1
                    if selected is not None:
                        trajectories = (active_abort_raw,)
                if selected is None:
                    elevation = atan2(
                        threat_position.z - reference.z,
                        hypot(
                            threat_position.x - reference.x,
                            threat_position.y - reference.y,
                        ),
                    )
                    trajectories = sampler.abort_candidates(
                        position,
                        azimuth,
                        now_ns,
                        escape_origin_enu=reference,
                        current_velocity_enu=velocity,
                        current_acceleration_enu=acceleration,
                        threat_elevation_rad=elevation,
                        maneuver_seed=maneuver_seed,
                        chunk_index=abort_chunk_index,
                        threat_position_enu=threat_position,
                        route_waypoint_enu=(
                            escape_route.next_waypoint_enu
                            if escape_route is not None
                            else None
                        ),
                    )
                    elapsed_s = 0.0
            elif decision.state.behavior == "RETURN_REFERENCE" and reference is not None:
                route_period_ns = int(
                    1_000_000_000 / config.planning.escape_route_hz
                )
                if (
                    last_recovery_route_ns is None
                    or now_ns - last_recovery_route_ns >= route_period_ns
                ):
                    recovery_route = route_planner.plan_to_goal(
                        current=position,
                        goal_enu=reference,
                        current_velocity_enu=velocity,
                        static_map=static_map,
                        map_age_s=map_age_s,
                        generated_ns=now_ns,
                    )
                    planner_diagnostics[
                        "recovery_route_available"
                        if recovery_route is not None
                        else "recovery_route_missing"
                    ] += 1
                    last_recovery_route_ns = now_ns
                elapsed_s = (
                    (now_ns - recovery_chunk_started_ns) / 1e9
                    if recovery_chunk_started_ns is not None
                    else 0.0
                )
                if (
                    active_recovery_raw is not None
                    and elapsed_s < config.planning.recovery_chunk_commit_s
                ):
                    selected, validations = sampler.validate_and_select(
                        (active_recovery_raw,),
                        now_ns=now_ns,
                        static_map=static_map,
                        people=people,
                        map_age_s=map_age_s,
                    )
                    for validation in validations:
                        if not validation.accepted:
                            planner_diagnostics[
                                f"recovery_active_rejected:{validation.reason}"
                            ] += 1
                    if selected is not None:
                        trajectories = (active_recovery_raw,)
                if selected is None:
                    trajectories = sampler.recovery_candidates(
                        position,
                        reference,
                        now_ns,
                        current_velocity_enu=velocity,
                        current_acceleration_enu=acceleration,
                        route_waypoint_enu=(
                            recovery_route.next_waypoint_enu
                            if recovery_route is not None
                            else None
                        ),
                    )
                    elapsed_s = 0.0
            if trajectories:
                if selected is None:
                    selected, validations = sampler.validate_and_select(
                        trajectories,
                        now_ns=now_ns,
                        static_map=static_map,
                        people=people,
                        threat_position_enu=threat_for_validation,
                        map_age_s=map_age_s,
                    )
                    phase = (
                        "abort"
                        if decision.state.behavior == "SAFE_DISTANCE"
                        else "recovery"
                    )
                    for validation in validations:
                        if not validation.accepted:
                            planner_diagnostics[
                                f"{phase}_candidate_rejected:{validation.reason}"
                            ] += 1
                if selected is None:
                    planner_diagnostics[
                        "abort_no_valid_candidate"
                        if decision.state.behavior == "SAFE_DISTANCE"
                        else "recovery_no_valid_candidate"
                    ] += 1
                    command_target = position
                    command_velocity = Position3D(0.0, 0.0, 0.0)
                else:
                    raw = next(
                        item
                        for item in trajectories
                        if item.candidate_id == selected.candidate_id
                    )
                    setpoint = validated_setpoint_from_trajectory(
                        raw,
                        selected,
                        validated_monotonic_ns=now_ns,
                        valid_for_ms=config.flight.safety_setpoint_reject_after_ms,
                        lookahead_s=(
                            config.planning.command_lookahead_s
                            + sampler.command_activation_delay_s
                        ),
                        trajectory_elapsed_s=(
                            elapsed_s
                            if decision.state.behavior
                            in ("SAFE_DISTANCE", "RETURN_REFERENCE")
                            else 0.0
                        ),
                    )
                    command_target = setpoint.position_enu
                    command_velocity = setpoint.velocity_enu
                    if (
                        decision.state.behavior == "SAFE_DISTANCE"
                        and raw is not active_abort_raw
                    ):
                        active_abort_raw = raw
                        abort_chunk_started_ns = now_ns
                        abort_chunk_index += 1
                        planner_diagnostics["abort_chunk_selected"] += 1
                    elif (
                        decision.state.behavior == "RETURN_REFERENCE"
                        and raw is not active_recovery_raw
                    ):
                        active_recovery_raw = raw
                        recovery_chunk_started_ns = now_ns
                        planner_diagnostics["recovery_chunk_selected"] += 1

        previous_velocity = velocity
        delta = Position3D(
            command_target.x - position.x,
            command_target.y - position.y,
            command_target.z - position.z,
        )
        # Small acceleration-limited tracking model.  It avoids the impossible
        # instantaneous velocity changes of the former position-step model, so
        # the planner sees the same inertia that its action chunks must honor.
        tracking_gain = 6.0 if decision.state.behavior == "RETURN_REFERENCE" else 2.0
        desired_velocity = Position3D(
            command_velocity.x + tracking_gain * delta.x,
            command_velocity.y + tracking_gain * delta.y,
            command_velocity.z + tracking_gain * delta.z,
        )
        desired_speed = sqrt(
            desired_velocity.x**2 + desired_velocity.y**2 + desired_velocity.z**2
        )
        if desired_speed > config.vehicle.maximum_speed_mps:
            factor = config.vehicle.maximum_speed_mps / desired_speed
            desired_velocity = Position3D(
                desired_velocity.x * factor,
                desired_velocity.y * factor,
                desired_velocity.z * factor,
            )
        velocity_change = Position3D(
            desired_velocity.x - velocity.x,
            desired_velocity.y - velocity.y,
            desired_velocity.z - velocity.z,
        )
        change_magnitude = sqrt(
            velocity_change.x**2
            + velocity_change.y**2
            + velocity_change.z**2
        )
        change_limit_mps2 = config.vehicle.maximum_acceleration_mps2
        if (
            velocity_change.x * velocity.x
            + velocity_change.y * velocity.y
            + velocity_change.z * velocity.z
            < 0.0
        ):
            change_limit_mps2 = min(
                change_limit_mps2,
                config.vehicle.maximum_braking_deceleration_mps2,
            )
        maximum_change = change_limit_mps2 * base_dt_s
        if change_magnitude > maximum_change:
            factor = maximum_change / change_magnitude
            velocity_change = Position3D(
                velocity_change.x * factor,
                velocity_change.y * factor,
                velocity_change.z * factor,
            )
        velocity = Position3D(
            velocity.x + velocity_change.x,
            velocity.y + velocity_change.y,
            velocity.z + velocity_change.z,
        )
        position = Position3D(
            position.x + velocity.x * base_dt_s,
            position.y + velocity.y * base_dt_s,
            position.z + velocity.z * base_dt_s,
        )
        if world is not None:
            position = world.advance(position)
        raw_acceleration = Position3D(
            (velocity.x - previous_velocity.x) / base_dt_s,
            (velocity.y - previous_velocity.y) / base_dt_s,
            (velocity.z - previous_velocity.z) / base_dt_s,
        )
        acceleration_magnitude = sqrt(
            raw_acceleration.x**2
            + raw_acceleration.y**2
            + raw_acceleration.z**2
        )
        if acceleration_magnitude > config.vehicle.maximum_acceleration_mps2:
            factor = config.vehicle.maximum_acceleration_mps2 / acceleration_magnitude
            acceleration = Position3D(
                raw_acceleration.x * factor,
                raw_acceleration.y * factor,
                raw_acceleration.z * factor,
            )
        else:
            acceleration = raw_acceleration
        speed = sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
        samples.append(
            SimulationSample(
                time_s=now_s,
                state=decision.state.state,
                behavior=decision.state.behavior,
                position_enu=position,
                speed_mps=speed,
                map_healthy=map_healthy,
                detection_dispatched=dispatched,
                detection_rate_hz=decision.tasks.detection_rate_hz,
            )
        )
    return ClosedLoopResult(
        tuple(samples),
        tuple(transitions),
        reference,
        threat_position,
        tuple(obstacles),
        world.name if world is not None else "deterministic",
        world.collision_count if world is not None else 0,
        tuple(sorted(planner_diagnostics.items())),
    )
