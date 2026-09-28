from __future__ import annotations

from dataclasses import dataclass
from hashlib import blake2b
from math import cos, isfinite, pi, sin, sqrt
from typing import Sequence

from .config import FlightConfig, MappingConfig, PlanningConfig, VehicleConfig
from .flight_guard import ValidatedSafetySetpoint
from .ports import Position3D, TrajectoryCandidate
from .trajectory_validation import (
    AxisAlignedGeofence,
    DynamicPerson,
    RawTrajectory,
    SpatialHashMap,
    TrajectoryValidation,
    TrajectoryValidator,
)


def _distance(first: Position3D, second: Position3D) -> float:
    return sqrt(
        (first.x - second.x) ** 2
        + (first.y - second.y) ** 2
        + (first.z - second.z) ** 2
    )


def _add(first: Position3D, second: Position3D) -> Position3D:
    return Position3D(first.x + second.x, first.y + second.y, first.z + second.z)


def _subtract(first: Position3D, second: Position3D) -> Position3D:
    return Position3D(first.x - second.x, first.y - second.y, first.z - second.z)


def _scale(vector: Position3D, scale: float) -> Position3D:
    return Position3D(vector.x * scale, vector.y * scale, vector.z * scale)


def _dot(first: Position3D, second: Position3D) -> float:
    return first.x * second.x + first.y * second.y + first.z * second.z


def _norm(vector: Position3D) -> float:
    return sqrt(_dot(vector, vector))


def _unit(vector: Position3D) -> Position3D:
    magnitude = _norm(vector)
    if magnitude <= 1e-9:
        raise ValueError("cannot normalize a zero vector")
    return _scale(vector, 1.0 / magnitude)


def _cross(first: Position3D, second: Position3D) -> Position3D:
    return Position3D(
        first.y * second.z - first.z * second.y,
        first.z * second.x - first.x * second.z,
        first.x * second.y - first.y * second.x,
    )


def _bounded(vector: Position3D, maximum: float) -> Position3D:
    magnitude = _norm(vector)
    return vector if magnitude <= maximum else _scale(vector, maximum / magnitude)


def _within_numeric_limit(value: float, limit: float) -> bool:
    """Accept round-off at a configured hard limit, but no physical excess."""

    return value <= limit + max(1e-9, abs(limit) * 1e-9)


@dataclass(frozen=True)
class VehicleMotionState:
    """Map-frame translational state at the instant planning starts."""

    position_enu: Position3D
    velocity_enu: Position3D = Position3D(0.0, 0.0, 0.0)
    acceleration_enu: Position3D = Position3D(0.0, 0.0, 0.0)


class SafetyTrajectorySampler:
    """Bounded threat-triggered retreat candidates; no pursuit or projectile model."""

    def __init__(
        self,
        planning: PlanningConfig,
        flight: FlightConfig,
        vehicle: VehicleConfig,
        mapping: MappingConfig,
    ):
        self._planning = planning
        self._flight = flight
        self._vehicle = vehicle
        self._mapping = mapping
        self._validator = TrajectoryValidator(
            minimum_obstacle_distance_m=flight.minimum_obstacle_distance_m,
            minimum_person_distance_m=flight.minimum_person_distance_m,
            maximum_speed_mps=planning.maximum_speed_mps,
            maximum_acceleration_mps2=planning.maximum_acceleration_mps2,
            maximum_jerk_mps3=planning.maximum_jerk_mps3,
            maximum_trajectory_age_ms=planning.maximum_trajectory_age_ms,
            geofence=AxisAlignedGeofence(
                Position3D(*planning.geofence_min_enu),
                Position3D(*planning.geofence_max_enu),
            ),
            maximum_braking_deceleration_mps2=(
                vehicle.maximum_braking_deceleration_mps2
            ),
            collision_radius_m=vehicle.collision_radius_m,
            position_uncertainty_sigma_m=vehicle.position_uncertainty_sigma_m,
            tracking_error_p99_m=vehicle.tracking_error_p99_m,
            map_registration_uncertainty_m=mapping.registration_uncertainty_m,
        )

    @property
    def command_activation_delay_s(self) -> float:
        return (
            self._mapping.planning_compute_budget_ms
            + self._mapping.command_transport_budget_ms
            + self._vehicle.control_response_latency_ms
        ) / 1000.0

    def abort_candidates(
        self,
        current: Position3D,
        threat_azimuth_rad: float,
        generated_ns: int,
        escape_origin_enu: Position3D | None = None,
        current_velocity_enu: Position3D = Position3D(0.0, 0.0, 0.0),
        current_acceleration_enu: Position3D = Position3D(0.0, 0.0, 0.0),
        threat_elevation_rad: float = 0.0,
        maneuver_seed: int = 0,
        chunk_index: int = 0,
        threat_position_enu: Position3D | None = None,
        route_waypoint_enu: Position3D | None = None,
    ) -> tuple[RawTrajectory, ...]:
        """Sample random endpoints on a forward-moving escape plane.

        ``escape_origin_enu`` is the vehicle position saved when ABORT starts.
        When the threat coordinate is available, the ray from the threat
        through that origin defines the positive escape axis.  Every replan
        projects the activation-delayed vehicle position onto that ray and
        places the next random plane one configured step farther forward.
        When a validated indoor ``route_waypoint_enu`` is supplied, it replaces
        that straight plane center and the random plane is oriented normal to
        the local route segment instead.

        Every endpoint becomes a time-parameterized action chunk.  The first
        part explicitly propagates the current velocity/acceleration while a
        new command is being computed, transported and taken up by the vehicle.
        A quintic segment then turns/brakes from that state toward the sampled
        endpoint with continuous position, velocity and acceleration.
        """

        escape_origin = escape_origin_enu or current
        values = (
            current.x,
            current.y,
            current.z,
            current_velocity_enu.x,
            current_velocity_enu.y,
            current_velocity_enu.z,
            current_acceleration_enu.x,
            current_acceleration_enu.y,
            current_acceleration_enu.z,
            threat_azimuth_rad,
            threat_elevation_rad,
            escape_origin.x,
            escape_origin.y,
            escape_origin.z,
        )
        if threat_position_enu is not None:
            values += (
                threat_position_enu.x,
                threat_position_enu.y,
                threat_position_enu.z,
            )
        if route_waypoint_enu is not None:
            values += (
                route_waypoint_enu.x,
                route_waypoint_enu.y,
                route_waypoint_enu.z,
            )
        if not all(isfinite(value) for value in values) or chunk_index < 0:
            raise ValueError("abort planning state and chunk index must be valid")

        state = VehicleMotionState(
            current,
            current_velocity_enu,
            _bounded(current_acceleration_enu, self._planning.maximum_acceleration_mps2),
        )
        if threat_position_enu is not None:
            # Exact threat -> ABORT-entry -> escape ray requested by the
            # safety concept.  A coincident threat/vehicle coordinate is not
            # a valid direction and must fail closed.
            escape_vector = _subtract(escape_origin, threat_position_enu)
            if _norm(escape_vector) <= 1e-6:
                return ()
            escape_z = _unit(escape_vector)
        else:
            # Compatibility path for replay/tests that only provide bearing.
            horizontal = cos(threat_elevation_rad)
            escape_z = _unit(
                Position3D(
                    -horizontal * cos(threat_azimuth_rad),
                    -horizontal * sin(threat_azimuth_rad),
                    -sin(threat_elevation_rad),
                )
            )
        delay_s = self.command_activation_delay_s
        delayed_position = _add(
            state.position_enu,
            _add(
                _scale(state.velocity_enu, delay_s),
                _scale(state.acceleration_enu, 0.5 * delay_s**2),
            ),
        )
        delayed_velocity = _add(
            state.velocity_enu, _scale(state.acceleration_enu, delay_s)
        )
        if route_waypoint_enu is None:
            # Receding-horizon progress: the plane is not fixed at one point.
            # It remains one full step ahead of the position the vehicle is
            # expected to occupy when this command actually takes effect.
            escape_progress_m = max(
                0.0, _dot(_subtract(delayed_position, escape_origin), escape_z)
            )
            escape_plane_center = _add(
                escape_origin,
                _scale(
                    escape_z,
                    escape_progress_m + self._planning.safe_distance_step_m,
                ),
            )
            candidate_axis = escape_z
            transverse_radius_m = self._planning.escape_transverse_radius_m
        else:
            # A low-rate indoor route changes only the local centerline.  The
            # high-rate action layer still samples keyed-random endpoints in a
            # plane normal to the next visible route segment.
            route_vector = _subtract(route_waypoint_enu, delayed_position)
            if _norm(route_vector) <= 1e-6:
                return ()
            candidate_axis = _unit(route_vector)
            escape_plane_center = route_waypoint_enu
            transverse_radius_m = self._planning.escape_route_random_radius_m
        local_x = _cross(Position3D(0.0, 0.0, 1.0), candidate_axis)
        if _norm(local_x) <= 1e-6:
            local_x = _cross(Position3D(1.0, 0.0, 0.0), candidate_axis)
        local_x = _unit(local_x)
        local_y = _unit(_cross(candidate_axis, local_x))
        # Every candidate includes a complete feasible stop.  The executor may
        # replace it with a newly validated chunk, but never relies on an
        # unvalidated continuation beyond a non-zero terminal velocity.
        terminal_velocity = Position3D(0.0, 0.0, 0.0)

        event_key = (maneuver_seed & ((1 << 128) - 1)).to_bytes(16, "big")
        result = []
        random_count = self._planning.escape_candidate_count
        if route_waypoint_enu is not None:
            # Reserve one deterministic centerline candidate as a narrow-door
            # fallback. Random candidates remain first and are selected first
            # whenever they pass the same independent safety validation.
            random_count -= 1
        for index in range(random_count):
            digest = blake2b(
                chunk_index.to_bytes(8, "big") + index.to_bytes(8, "big"),
                digest_size=16,
                key=event_key,
                person=b"omni-escape-v1",
            ).digest()
            uniform_radius = int.from_bytes(digest[:8], "big") / 2**64
            uniform_angle = int.from_bytes(digest[8:], "big") / 2**64
            # sqrt produces a uniform area distribution over the ellipse.
            radius = sqrt(uniform_radius)
            angle = 2.0 * pi * uniform_angle
            random_x = (
                transverse_radius_m * radius * cos(angle)
            )
            random_y = self._planning.escape_vertical_radius_m * radius * sin(angle)
            goal = _add(
                escape_plane_center,
                _add(_scale(local_x, random_x), _scale(local_y, random_y)),
            )
            result.append(
                self._action_chunk(
                    f"abort-{generated_ns}-chunk-{chunk_index}-{index}",
                    state,
                    delayed_position,
                    delayed_velocity,
                    terminal_velocity,
                    goal,
                    generated_ns,
                    delay_s,
                )
            )
        if route_waypoint_enu is not None:
            index = self._planning.escape_candidate_count - 1
            result.append(
                self._action_chunk(
                    f"abort-{generated_ns}-chunk-{chunk_index}-{index}",
                    state,
                    delayed_position,
                    delayed_velocity,
                    terminal_velocity,
                    route_waypoint_enu,
                    generated_ns,
                    delay_s,
                )
            )
        return tuple(result)

    def _action_chunk(
        self,
        candidate_id: str,
        state: VehicleMotionState,
        delayed_position: Position3D,
        delayed_velocity: Position3D,
        terminal_velocity: Position3D,
        goal: Position3D,
        generated_ns: int,
        delay_s: float,
    ) -> RawTrajectory:
        distance = _distance(delayed_position, goal)
        duration_s = max(
            self._planning.trajectory_duration_s,
            2.0 * distance / self._planning.maximum_speed_mps,
            1.5
            * _distance(delayed_velocity, terminal_velocity)
            / self._vehicle.maximum_braking_deceleration_mps2,
        )
        points: tuple[Position3D, ...] = ()
        for _ in range(8):
            points = self._sample_quintic_chunk(
                state,
                delayed_position,
                delayed_velocity,
                terminal_velocity,
                goal,
                delay_s,
                duration_s,
            )
            interval_s = (delay_s + duration_s) / (len(points) - 1)
            if self._discrete_dynamics_are_feasible(points, interval_s):
                break
            duration_s *= 1.2
        return RawTrajectory(
            candidate_id,
            generated_ns,
            (delay_s + duration_s) / (len(points) - 1),
            points,
            goal,
        )

    def _sample_quintic_chunk(
        self,
        state: VehicleMotionState,
        delayed_position: Position3D,
        delayed_velocity: Position3D,
        terminal_velocity: Position3D,
        goal: Position3D,
        delay_s: float,
        duration_s: float,
    ) -> tuple[Position3D, ...]:
        coefficients = tuple(
            self._quintic_coefficients(p0, v0, a0, pf, vf, duration_s)
            for p0, v0, a0, pf, vf in zip(
                (delayed_position.x, delayed_position.y, delayed_position.z),
                (delayed_velocity.x, delayed_velocity.y, delayed_velocity.z),
                (
                    state.acceleration_enu.x,
                    state.acceleration_enu.y,
                    state.acceleration_enu.z,
                ),
                (goal.x, goal.y, goal.z),
                (terminal_velocity.x, terminal_velocity.y, terminal_velocity.z),
            )
        )
        total_s = delay_s + duration_s
        points = []
        for index in range(self._planning.trajectory_points):
            time_s = total_s * index / (self._planning.trajectory_points - 1)
            if time_s <= delay_s:
                point = _add(
                    state.position_enu,
                    _add(
                        _scale(state.velocity_enu, time_s),
                        _scale(state.acceleration_enu, 0.5 * time_s**2),
                    ),
                )
            else:
                local_time = time_s - delay_s
                axes = []
                for axis in coefficients:
                    axes.append(
                        sum(value * local_time**power for power, value in enumerate(axis))
                    )
                point = Position3D(*axes)
            points.append(point)
        points[0] = state.position_enu
        points[-1] = goal
        return tuple(points)

    @staticmethod
    def _quintic_coefficients(
        p0: float,
        v0: float,
        a0: float,
        pf: float,
        vf: float,
        duration_s: float,
    ) -> tuple[float, float, float, float, float, float]:
        displacement = pf - (p0 + v0 * duration_s + 0.5 * a0 * duration_s**2)
        velocity_delta = vf - (v0 + a0 * duration_s)
        acceleration_delta = -a0
        c3 = (
            10.0 * displacement
            - 4.0 * velocity_delta * duration_s
            + 0.5 * acceleration_delta * duration_s**2
        ) / duration_s**3
        c4 = (
            -15.0 * displacement
            + 7.0 * velocity_delta * duration_s
            - acceleration_delta * duration_s**2
        ) / duration_s**4
        c5 = (
            6.0 * displacement
            - 3.0 * velocity_delta * duration_s
            + 0.5 * acceleration_delta * duration_s**2
        ) / duration_s**5
        return p0, v0, 0.5 * a0, c3, c4, c5

    def _discrete_dynamics_are_feasible(
        self, points: tuple[Position3D, ...], interval_s: float
    ) -> bool:
        velocities = tuple(
            _scale(
                Position3D(
                    second.x - first.x,
                    second.y - first.y,
                    second.z - first.z,
                ),
                1.0 / interval_s,
            )
            for first, second in zip(points, points[1:])
        )
        accelerations = tuple(
            _scale(
                Position3D(
                    second.x - first.x,
                    second.y - first.y,
                    second.z - first.z,
                ),
                1.0 / interval_s,
            )
            for first, second in zip(velocities, velocities[1:])
        )
        jerks = tuple(
            _scale(
                Position3D(
                    second.x - first.x,
                    second.y - first.y,
                    second.z - first.z,
                ),
                1.0 / interval_s,
            )
            for first, second in zip(accelerations, accelerations[1:])
        )
        if any(
            not _within_numeric_limit(_norm(value), self._planning.maximum_speed_mps)
            for value in velocities
        ):
            return False
        for velocity, acceleration in zip(velocities, accelerations):
            if not _within_numeric_limit(
                _norm(acceleration), self._planning.maximum_acceleration_mps2
            ):
                return False
            speed = _norm(velocity)
            if speed > 1e-6 and not _within_numeric_limit(
                -_dot(acceleration, velocity) / speed,
                self._vehicle.maximum_braking_deceleration_mps2,
            ):
                return False
        return not any(
            not _within_numeric_limit(_norm(value), self._planning.maximum_jerk_mps3)
            for value in jerks
        )

    def recovery_candidate(
        self,
        current: Position3D,
        reference: Position3D,
        generated_ns: int,
    ) -> RawTrajectory:
        return self.recovery_candidates(current, reference, generated_ns)[0]

    def recovery_candidates(
        self,
        current: Position3D,
        reference: Position3D,
        generated_ns: int,
        *,
        current_velocity_enu: Position3D = Position3D(0.0, 0.0, 0.0),
        current_acceleration_enu: Position3D = Position3D(0.0, 0.0, 0.0),
        route_waypoint_enu: Position3D | None = None,
    ) -> tuple[RawTrajectory, ...]:
        """Return dynamics-aware recovery chunks toward a route or reference.

        A known-free indoor route supplies one directly visible waypoint. The
        direct and 60-degree alternatives remain a compatibility fallback when
        no route is available. Every candidate propagates command latency and
        current inertia before braking to rest at its endpoint.
        """

        values = (
            current.x,
            current.y,
            current.z,
            reference.x,
            reference.y,
            reference.z,
            current_velocity_enu.x,
            current_velocity_enu.y,
            current_velocity_enu.z,
            current_acceleration_enu.x,
            current_acceleration_enu.y,
            current_acceleration_enu.z,
        )
        if route_waypoint_enu is not None:
            values += (
                route_waypoint_enu.x,
                route_waypoint_enu.y,
                route_waypoint_enu.z,
            )
        if not all(isfinite(value) for value in values):
            raise ValueError("recovery planning state must be finite")
        state = VehicleMotionState(
            current,
            current_velocity_enu,
            _bounded(current_acceleration_enu, self._planning.maximum_acceleration_mps2),
        )
        delay_s = self.command_activation_delay_s
        delayed_position = _add(
            state.position_enu,
            _add(
                _scale(state.velocity_enu, delay_s),
                _scale(state.acceleration_enu, 0.5 * delay_s**2),
            ),
        )
        delayed_velocity = _add(
            state.velocity_enu, _scale(state.acceleration_enu, delay_s)
        )
        terminal_velocity = Position3D(0.0, 0.0, 0.0)

        def chunk(label: str, goal: Position3D) -> RawTrajectory:
            return self._action_chunk(
                f"recovery-{generated_ns}-{label}",
                state,
                delayed_position,
                delayed_velocity,
                terminal_velocity,
                goal,
                generated_ns,
                delay_s,
            )

        if route_waypoint_enu is not None:
            return (chunk("route", route_waypoint_enu),)

        distance = _distance(current, reference)
        goal = reference
        if distance > self._planning.safe_distance_step_m:
            fraction = self._planning.safe_distance_step_m / distance
            goal = Position3D(
                current.x + (reference.x - current.x) * fraction,
                current.y + (reference.y - current.y) * fraction,
                current.z + (reference.z - current.z) * fraction,
            )
        direct = chunk("direct", goal)
        horizontal = sqrt((goal.x - current.x) ** 2 + (goal.y - current.y) ** 2)
        if horizontal <= 0.5:
            return (direct,)
        # A curved path that returns to the same direct endpoint is useless
        # when that endpoint itself lies inside an obstacle exclusion band.
        # Instead, offer two 60-degree forward side waypoints.  Replanning
        # repeats these bounded steps until a direct route to the saved
        # reference becomes clear.
        cosine = 0.5
        sine = sqrt(3.0) / 2.0
        dx = goal.x - current.x
        dy = goal.y - current.y
        left_goal = Position3D(
            current.x + cosine * dx - sine * dy,
            current.y + sine * dx + cosine * dy,
            goal.z,
        )
        right_goal = Position3D(
            current.x + cosine * dx + sine * dy,
            current.y - sine * dx + cosine * dy,
            goal.z,
        )
        return (
            direct,
            chunk("left", left_goal),
            chunk("right", right_goal),
        )

    def validate_and_select(
        self,
        trajectories: Sequence[RawTrajectory],
        *,
        now_ns: int,
        static_map: SpatialHashMap,
        people: Sequence[DynamicPerson] = (),
        threat_position_enu: Position3D | None = None,
        map_age_s: float = 0.0,
    ) -> tuple[TrajectoryCandidate | None, tuple[TrajectoryValidation, ...]]:
        validations = tuple(
            self._validator.validate(
                trajectory,
                now_ns=now_ns,
                static_map=static_map,
                people=people,
                threat_position_enu=threat_position_enu,
                map_age_s=map_age_s,
            )
            for trajectory in trajectories
        )
        candidates = tuple(
            result.candidate
            for result in validations
            if result.accepted and result.candidate is not None
        )
        # Candidate order is itself keyed-random for ABORT and direct-first for
        # RECOVERY.  Every item here already passed the independent validator,
        # so picking the first keeps the evasive endpoint unpredictable without
        # sacrificing any configured hard safety threshold.
        selected = candidates[0] if candidates else None
        return selected, validations

    def _smooth_line(
        self,
        candidate_id: str,
        start: Position3D,
        goal: Position3D,
        generated_ns: int,
    ) -> RawTrajectory:
        count = self._planning.trajectory_points
        points = []
        for index in range(count):
            normalized = index / (count - 1)
            blend = 3.0 * normalized**2 - 2.0 * normalized**3
            points.append(
                Position3D(
                    start.x + (goal.x - start.x) * blend,
                    start.y + (goal.y - start.y) * blend,
                    start.z + (goal.z - start.z) * blend,
                )
            )
        sampled = tuple(points)
        duration = self._dynamics_safe_duration(sampled)
        return RawTrajectory(
            candidate_id,
            generated_ns,
            duration / (count - 1),
            sampled,
            goal,
        )

    def _smooth_arc(
        self,
        candidate_id: str,
        start: Position3D,
        goal: Position3D,
        generated_ns: int,
        lateral_offset_m: float,
    ) -> RawTrajectory:
        count = self._planning.trajectory_points
        dx = goal.x - start.x
        dy = goal.y - start.y
        horizontal = sqrt(dx * dx + dy * dy)
        normal_x = -dy / horizontal
        normal_y = dx / horizontal
        points = []
        for index in range(count):
            normalized = index / (count - 1)
            # Keep forward progress non-zero when a short-lived path is
            # regenerated at 30 Hz; otherwise every replan restarts from the
            # zero-velocity end of an easing curve and can stall indefinitely.
            blend = normalized
            # Begin turning immediately. A zero-slope hump first follows the
            # blocked direct line and can lose clearance when recovery starts
            # close to an obstacle after an ABORT weave.
            hump = sin(pi * blend)
            offset = lateral_offset_m * hump
            points.append(
                Position3D(
                    start.x + dx * blend + normal_x * offset,
                    start.y + dy * blend + normal_y * offset,
                    start.z + (goal.z - start.z) * blend,
                )
            )
        duration = self._dynamics_safe_duration(tuple(points))
        return RawTrajectory(
            candidate_id,
            generated_ns,
            duration / (count - 1),
            tuple(points),
            goal,
        )

    def _dynamics_safe_duration(self, points: tuple[Position3D, ...]) -> float:
        """Scale a fixed path in time to respect finite-difference limits."""

        count = len(points)
        unit_interval = 1.0 / (count - 1)
        velocities = [
            Position3D(
                (second.x - first.x) / unit_interval,
                (second.y - first.y) / unit_interval,
                (second.z - first.z) / unit_interval,
            )
            for first, second in zip(points, points[1:])
        ]
        accelerations = [
            Position3D(
                (second.x - first.x) / unit_interval,
                (second.y - first.y) / unit_interval,
                (second.z - first.z) / unit_interval,
            )
            for first, second in zip(velocities, velocities[1:])
        ]
        jerks = [
            Position3D(
                (second.x - first.x) / unit_interval,
                (second.y - first.y) / unit_interval,
                (second.z - first.z) / unit_interval,
            )
            for first, second in zip(accelerations, accelerations[1:])
        ]

        def largest(vectors: Sequence[Position3D]) -> float:
            return max(
                (sqrt(item.x**2 + item.y**2 + item.z**2) for item in vectors),
                default=0.0,
            )

        duration = self._planning.trajectory_duration_s
        duration = max(duration, largest(velocities) / self._planning.maximum_speed_mps)
        duration = max(
            duration,
            sqrt(
                largest(accelerations)
                / min(
                    self._planning.maximum_acceleration_mps2,
                    self._vehicle.maximum_braking_deceleration_mps2,
                )
            ),
        )
        duration = max(
            duration,
            (largest(jerks) / self._planning.maximum_jerk_mps3) ** (1.0 / 3.0),
        )
        return duration * 1.01


def validated_setpoint_from_trajectory(
    trajectory: RawTrajectory,
    candidate: TrajectoryCandidate,
    *,
    validated_monotonic_ns: int,
    valid_for_ms: float,
    lookahead_s: float,
    trajectory_elapsed_s: float = 0.0,
) -> ValidatedSafetySetpoint:
    """Sample a freshly validated path without extending the raw path's trust.

    The returned timestamp denotes the onboard validation time, not the external
    planner generation time.  The caller must revalidate the full path whenever
    the map or people change and before this short validity interval expires.
    """

    if valid_for_ms <= 0.0 or lookahead_s <= 0.0 or trajectory_elapsed_s < 0.0:
        raise ValueError("setpoint validity and lookahead must be positive")
    if candidate.candidate_id != trajectory.candidate_id:
        raise ValueError("candidate does not correspond to raw trajectory")
    if len(trajectory.points) < 2 or trajectory.point_interval_s <= 0.0:
        raise ValueError("trajectory needs at least two timed points")
    index = min(
        len(trajectory.points) - 1,
        max(
            1,
            int(
                round(
                    (trajectory_elapsed_s + lookahead_s)
                    / trajectory.point_interval_s
                )
            ),
        ),
    )
    previous = trajectory.points[index - 1]
    target = trajectory.points[index]
    interval = trajectory.point_interval_s
    velocity = Position3D(
        (target.x - previous.x) / interval,
        (target.y - previous.y) / interval,
        (target.z - previous.z) / interval,
    )
    return ValidatedSafetySetpoint(
        candidate_id=candidate.candidate_id,
        generated_monotonic_ns=validated_monotonic_ns,
        valid_until_monotonic_ns=(
            validated_monotonic_ns + int(valid_for_ms * 1_000_000)
        ),
        position_enu=target,
        velocity_enu=velocity,
        minimum_obstacle_distance_m=candidate.minimum_obstacle_distance_m,
        minimum_person_distance_m=candidate.minimum_person_distance_m,
        dynamic_collision_probability=candidate.dynamic_collision_probability,
        moves_toward_threat=candidate.moves_toward_threat,
    )
