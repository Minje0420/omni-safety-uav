from __future__ import annotations

from dataclasses import dataclass
from math import ceil, exp, inf, isfinite, sqrt
from typing import Iterable, Sequence

from .ports import Position3D, TrajectoryCandidate


def _distance(first: Position3D, second: Position3D) -> float:
    return sqrt(
        (first.x - second.x) ** 2
        + (first.y - second.y) ** 2
        + (first.z - second.z) ** 2
    )


def _exceeds_numeric_limit(value: float, limit: float) -> bool:
    """Reject real limit violations without rejecting floating-point noise."""

    return value > limit + max(1e-9, abs(limit) * 1e-9)


@dataclass(frozen=True)
class AxisAlignedGeofence:
    minimum: Position3D
    maximum: Position3D

    def contains(self, point: Position3D) -> bool:
        return (
            self.minimum.x <= point.x <= self.maximum.x
            and self.minimum.y <= point.y <= self.maximum.y
            and self.minimum.z <= point.z <= self.maximum.z
        )


@dataclass(frozen=True)
class DynamicPerson:
    track_id: str
    position_enu: Position3D
    velocity_enu: Position3D
    observed_monotonic_ns: int
    position_sigma_m: float


@dataclass(frozen=True)
class RawTrajectory:
    candidate_id: str
    generated_monotonic_ns: int
    point_interval_s: float
    points: tuple[Position3D, ...]
    goal_enu: Position3D


@dataclass(frozen=True)
class TrajectoryValidation:
    accepted: bool
    reason: str
    candidate: TrajectoryCandidate | None


class SpatialHashMap:
    def __init__(
        self,
        points: Iterable[Position3D],
        voxel_size_m: float = 0.5,
        *,
        known_free_points: Iterable[Position3D] = (),
        enforce_known_free: bool = False,
    ):
        if voxel_size_m <= 0:
            raise ValueError("voxel size must be positive")
        self.voxel_size_m = voxel_size_m
        self._cells: dict[tuple[int, int, int], list[Position3D]] = {}
        for point in points:
            self._cells.setdefault(self._key(point), []).append(point)
        self._known_free_cells = {self._key(point) for point in known_free_points}
        self._known_free_cells.difference_update(self._cells)
        self.enforce_known_free = enforce_known_free

    def _key(self, point: Position3D) -> tuple[int, int, int]:
        scale = self.voxel_size_m
        return (int(point.x // scale), int(point.y // scale), int(point.z // scale))

    def cell_key(self, point: Position3D) -> tuple[int, int, int]:
        """Return the voxel containing ``point`` for bounded route planning."""

        return self._key(point)

    def cell_center(self, key: tuple[int, int, int]) -> Position3D:
        """Return a metric map-frame center for a voxel key."""

        half = self.voxel_size_m / 2.0
        return Position3D(
            key[0] * self.voxel_size_m + half,
            key[1] * self.voxel_size_m + half,
            key[2] * self.voxel_size_m + half,
        )

    @property
    def known_free_cell_keys(self) -> frozenset[tuple[int, int, int]]:
        """Expose an immutable snapshot without leaking mutable map storage."""

        return frozenset(self._known_free_cells)

    @property
    def occupied_cell_keys(self) -> frozenset[tuple[int, int, int]]:
        return frozenset(self._cells)

    def occupied_points(self) -> tuple[Position3D, ...]:
        """Return immutable obstacle samples for one-shot grid inflation."""

        return tuple(point for points in self._cells.values() for point in points)

    def is_cell_occupied(self, key: tuple[int, int, int]) -> bool:
        return key in self._cells

    def nearest_distance(self, point: Position3D, search_radius_m: float) -> float:
        return self.nearest_obstacle(point, search_radius_m)[0]

    def is_known_free(self, point: Position3D) -> bool:
        if not self.enforce_known_free:
            return True
        key = self._key(point)
        return key in self._known_free_cells and key not in self._cells

    def nearest_obstacle(
        self, point: Position3D, search_radius_m: float
    ) -> tuple[float, Position3D | None]:
        cell = self._key(point)
        radius = int(ceil(search_radius_m / self.voxel_size_m))
        closest = inf
        closest_point = None
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                for dz in range(-radius, radius + 1):
                    for obstacle in self._cells.get(
                        (cell[0] + dx, cell[1] + dy, cell[2] + dz), ()
                    ):
                        distance = _distance(point, obstacle)
                        if distance < closest:
                            closest = distance
                            closest_point = obstacle
        return closest, closest_point


class TrajectoryValidator:
    """Independent onboard validation over planner output and current world state."""

    def __init__(
        self,
        *,
        minimum_obstacle_distance_m: float,
        minimum_person_distance_m: float,
        maximum_speed_mps: float,
        maximum_acceleration_mps2: float,
        maximum_jerk_mps3: float,
        maximum_trajectory_age_ms: float,
        geofence: AxisAlignedGeofence,
        maximum_braking_deceleration_mps2: float | None = None,
        collision_radius_m: float = 0.0,
        position_uncertainty_sigma_m: float = 0.0,
        tracking_error_p99_m: float = 0.0,
        map_registration_uncertainty_m: float = 0.0,
    ) -> None:
        if min(
            minimum_obstacle_distance_m,
            minimum_person_distance_m,
            maximum_speed_mps,
            maximum_acceleration_mps2,
            maximum_jerk_mps3,
            maximum_trajectory_age_ms,
        ) <= 0:
            raise ValueError("trajectory limits must be positive")
        self._minimum_obstacle = minimum_obstacle_distance_m
        self._minimum_person = minimum_person_distance_m
        self._maximum_speed = maximum_speed_mps
        self._maximum_acceleration = maximum_acceleration_mps2
        self._maximum_braking = (
            maximum_acceleration_mps2
            if maximum_braking_deceleration_mps2 is None
            else maximum_braking_deceleration_mps2
        )
        self._maximum_jerk = maximum_jerk_mps3
        self._maximum_age_ns = int(maximum_trajectory_age_ms * 1_000_000)
        self._geofence = geofence
        if self._maximum_braking <= 0.0 or min(
            collision_radius_m,
            position_uncertainty_sigma_m,
            tracking_error_p99_m,
            map_registration_uncertainty_m,
        ) < 0.0:
            raise ValueError("trajectory uncertainty limits cannot be negative")
        self._collision_radius = collision_radius_m
        self._position_uncertainty = position_uncertainty_sigma_m
        self._tracking_error = tracking_error_p99_m
        self._map_registration_uncertainty = map_registration_uncertainty_m

    def validate(
        self,
        trajectory: RawTrajectory,
        *,
        now_ns: int,
        static_map: SpatialHashMap,
        people: Sequence[DynamicPerson] = (),
        threat_position_enu: Position3D | None = None,
        map_age_s: float = 0.0,
    ) -> TrajectoryValidation:
        if not isfinite(map_age_s) or map_age_s < 0.0:
            return TrajectoryValidation(False, "invalid_map_age", None)
        age_ns = now_ns - trajectory.generated_monotonic_ns
        if age_ns < 0 or age_ns > self._maximum_age_ns:
            return TrajectoryValidation(False, "stale_trajectory", None)
        if trajectory.point_interval_s <= 0 or len(trajectory.points) < 2:
            return TrajectoryValidation(False, "empty_or_invalid_trajectory", None)
        coordinates = [
            value
            for point in (*trajectory.points, trajectory.goal_enu)
            for value in (point.x, point.y, point.z)
        ]
        if not all(isfinite(value) for value in coordinates):
            return TrajectoryValidation(False, "non_finite_trajectory", None)
        if any(not self._geofence.contains(point) for point in trajectory.points):
            return TrajectoryValidation(False, "geofence_violation", None)
        velocities = []
        for first, second in zip(trajectory.points, trajectory.points[1:]):
            velocity = Position3D(
                (second.x - first.x) / trajectory.point_interval_s,
                (second.y - first.y) / trajectory.point_interval_s,
                (second.z - first.z) / trajectory.point_interval_s,
            )
            speed = sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
            if _exceeds_numeric_limit(speed, self._maximum_speed):
                return TrajectoryValidation(False, "speed_limit_violation", None)
            velocities.append(velocity)
        accelerations = []
        for first, second in zip(velocities, velocities[1:]):
            acceleration = Position3D(
                (second.x - first.x) / trajectory.point_interval_s,
                (second.y - first.y) / trajectory.point_interval_s,
                (second.z - first.z) / trajectory.point_interval_s,
            )
            magnitude = sqrt(
                acceleration.x**2 + acceleration.y**2 + acceleration.z**2
            )
            if _exceeds_numeric_limit(magnitude, self._maximum_acceleration):
                return TrajectoryValidation(False, "acceleration_limit_violation", None)
            first_speed = sqrt(first.x**2 + first.y**2 + first.z**2)
            if first_speed > 1e-6:
                opposing = -(
                    acceleration.x * first.x
                    + acceleration.y * first.y
                    + acceleration.z * first.z
                ) / first_speed
                if _exceeds_numeric_limit(opposing, self._maximum_braking):
                    return TrajectoryValidation(False, "braking_limit_violation", None)
            accelerations.append(acceleration)
        for first, second in zip(accelerations, accelerations[1:]):
            jerk = sqrt(
                ((second.x - first.x) / trajectory.point_interval_s) ** 2
                + ((second.y - first.y) / trajectory.point_interval_s) ** 2
                + ((second.z - first.z) / trajectory.point_interval_s) ** 2
            )
            if _exceeds_numeric_limit(jerk, self._maximum_jerk):
                return TrajectoryValidation(False, "jerk_limit_violation", None)

        for person in people:
            values = (
                person.position_enu.x,
                person.position_enu.y,
                person.position_enu.z,
                person.velocity_enu.x,
                person.velocity_enu.y,
                person.velocity_enu.z,
                person.position_sigma_m,
            )
            if not all(isfinite(value) for value in values) or person.position_sigma_m < 0.0:
                return TrajectoryValidation(False, "invalid_person_prediction", None)
            if person.observed_monotonic_ns > now_ns:
                return TrajectoryValidation(False, "future_person_observation", None)

        minimum_obstacle = inf
        minimum_person = inf
        collision_probability = 0.0
        obstacle_clearance_violation = False
        unknown_space_violation = False
        fixed_vehicle_envelope = (
            self._collision_radius
            + 3.0 * self._position_uncertainty
            + self._tracking_error
            + self._map_registration_uncertainty
            + static_map.voxel_size_m * sqrt(3.0) / 2.0
        )
        fixed_clearance = max(self._minimum_obstacle, fixed_vehicle_envelope)
        maximum_search_radius = (
            fixed_clearance
            + self._maximum_speed * map_age_s
            + 0.5 * self._maximum_acceleration * map_age_s**2
        )
        samples = self._dense_samples(trajectory)
        for point, prediction_s, velocity in samples:
            if not static_map.is_known_free(point):
                unknown_space_violation = True
            obstacle_distance, obstacle = static_map.nearest_obstacle(
                point, maximum_search_radius
            )
            minimum_obstacle = min(minimum_obstacle, obstacle_distance)
            if obstacle is not None and obstacle_distance <= 1e-9:
                obstacle_clearance_violation = True
            elif obstacle is not None:
                toward_x = (obstacle.x - point.x) / obstacle_distance
                toward_y = (obstacle.y - point.y) / obstacle_distance
                toward_z = (obstacle.z - point.z) / obstacle_distance
                closing_speed = max(
                    0.0,
                    velocity.x * toward_x
                    + velocity.y * toward_y
                    + velocity.z * toward_z,
                )
                required_clearance = (
                    fixed_clearance
                    + closing_speed * map_age_s
                    + 0.5 * self._maximum_acceleration * map_age_s**2
                )
                if obstacle_distance < required_clearance:
                    obstacle_clearance_violation = True
            for person in people:
                observation_age_s = max(0.0, (now_ns - person.observed_monotonic_ns) / 1e9)
                horizon_s = observation_age_s + prediction_s
                predicted = Position3D(
                    person.position_enu.x + person.velocity_enu.x * horizon_s,
                    person.position_enu.y + person.velocity_enu.y * horizon_s,
                    person.position_enu.z + person.velocity_enu.z * horizon_s,
                )
                distance = _distance(point, predicted)
                minimum_person = min(minimum_person, distance)
                sigma = max(0.25, person.position_sigma_m + 0.25 * horizon_s)
                collision_probability = max(
                    collision_probability,
                    exp(-0.5 * (distance / sigma) ** 2),
                )

        # Infinity means "nothing was found inside the configured search
        # radius".  Publish the conservative guaranteed lower bound instead;
        # DDS/JSON consumers should not need non-finite float handling.
        if not isfinite(minimum_obstacle):
            minimum_obstacle = self._minimum_obstacle
        if not isfinite(minimum_person):
            minimum_person = self._minimum_person

        reaches_goal = _distance(trajectory.points[-1], trajectory.goal_enu) <= 0.35
        moves_toward = False
        if threat_position_enu is not None and len(trajectory.points) >= 2:
            starting_distance = _distance(
                trajectory.points[0], threat_position_enu
            )
            moves_toward = any(
                _distance(point, threat_position_enu) + 0.10 < starting_distance
                for point in trajectory.points[1:]
            )
        candidate = TrajectoryCandidate(
            candidate_id=trajectory.candidate_id,
            points=trajectory.points,
            minimum_obstacle_distance_m=minimum_obstacle,
            minimum_person_distance_m=minimum_person,
            dynamic_collision_probability=collision_probability,
            reaches_goal=reaches_goal,
            moves_toward_threat=moves_toward,
        )
        if obstacle_clearance_violation:
            return TrajectoryValidation(False, "obstacle_clearance_violation", candidate)
        if unknown_space_violation:
            return TrajectoryValidation(False, "unknown_space_violation", candidate)
        if minimum_person < self._minimum_person:
            return TrajectoryValidation(False, "person_clearance_violation", candidate)
        if collision_probability > 0.05:
            return TrajectoryValidation(False, "dynamic_collision_risk", candidate)
        if moves_toward:
            return TrajectoryValidation(False, "toward_threat_motion", candidate)
        if not reaches_goal:
            return TrajectoryValidation(False, "goal_not_reached", candidate)
        return TrajectoryValidation(True, "accepted", candidate)

    def _dense_samples(
        self, trajectory: RawTrajectory
    ) -> tuple[tuple[Position3D, float, Position3D], ...]:
        """Densify segments so a thin obstacle cannot fall between path points."""

        maximum_spacing = min(
            self._minimum_obstacle / 4.0,
            self._minimum_person / 4.0,
            0.25,
        )
        result: list[tuple[Position3D, float, Position3D]] = []
        for index, (first, second) in enumerate(
            zip(trajectory.points, trajectory.points[1:])
        ):
            subdivisions = max(1, int(ceil(_distance(first, second) / maximum_spacing)))
            velocity = Position3D(
                (second.x - first.x) / trajectory.point_interval_s,
                (second.y - first.y) / trajectory.point_interval_s,
                (second.z - first.z) / trajectory.point_interval_s,
            )
            for step in range(subdivisions):
                fraction = step / subdivisions
                result.append(
                    (
                        Position3D(
                            first.x + (second.x - first.x) * fraction,
                            first.y + (second.y - first.y) * fraction,
                            first.z + (second.z - first.z) * fraction,
                        ),
                        (index + fraction) * trajectory.point_interval_s,
                        velocity,
                    )
                )
        final_velocity = Position3D(
            (trajectory.points[-1].x - trajectory.points[-2].x)
            / trajectory.point_interval_s,
            (trajectory.points[-1].y - trajectory.points[-2].y)
            / trajectory.point_interval_s,
            (trajectory.points[-1].z - trajectory.points[-2].z)
            / trajectory.point_interval_s,
        )
        result.append(
            (
                trajectory.points[-1],
                (len(trajectory.points) - 1) * trajectory.point_interval_s,
                final_velocity,
            )
        )
        return tuple(result)
