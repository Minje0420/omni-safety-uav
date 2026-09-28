from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from math import ceil, hypot, inf, isfinite, sqrt

from .config import FlightConfig, MappingConfig, PlanningConfig, VehicleConfig
from .ports import Position3D
from .trajectory_validation import AxisAlignedGeofence, SpatialHashMap


GridKey = tuple[int, int, int]


def _distance(first: Position3D, second: Position3D) -> float:
    return sqrt(
        (first.x - second.x) ** 2
        + (first.y - second.y) ** 2
        + (first.z - second.z) ** 2
    )


@dataclass(frozen=True)
class IndoorEscapeRoute:
    """A collision-inflated 2.5D route and its next directly visible waypoint."""

    generated_monotonic_ns: int
    points: tuple[Position3D, ...]
    next_waypoint_enu: Position3D
    goal_enu: Position3D
    required_clearance_m: float
    expanded_cells: int


class IndoorEscapeRoutePlanner:
    """Find a local building route before randomized action-chunk sampling.

    The search stays in the current altitude voxel layer.  Unknown cells are
    never expanded, diagonal corner cutting is forbidden, and obstacles are
    inflated by the vehicle envelope plus map-age motion.  A bounded Dijkstra
    search chooses a reachable cell that increases distance from the threat;
    line-of-sight shortening then supplies one local waypoint to the existing
    dynamics-aware action planner.
    """

    _NEIGHBORS = (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    )

    def __init__(
        self,
        planning: PlanningConfig,
        flight: FlightConfig,
        vehicle: VehicleConfig,
        mapping: MappingConfig,
    ) -> None:
        self._planning = planning
        self._flight = flight
        self._vehicle = vehicle
        self._mapping = mapping
        self._geofence = AxisAlignedGeofence(
            Position3D(*planning.geofence_min_enu),
            Position3D(*planning.geofence_max_enu),
        )

    def required_clearance_m(self, speed_mps: float, map_age_s: float) -> float:
        """Conservative route-level wall inflation for a stale local map."""

        if not all(isfinite(value) and value >= 0.0 for value in (speed_mps, map_age_s)):
            raise ValueError("route speed and map age must be finite and non-negative")
        vehicle_envelope = (
            self._vehicle.collision_radius_m
            + 3.0 * self._vehicle.position_uncertainty_sigma_m
            + self._vehicle.tracking_error_p99_m
            + self._mapping.registration_uncertainty_m
            + self._planning.voxel_size_m * sqrt(3.0) / 2.0
        )
        return (
            max(self._flight.minimum_obstacle_distance_m, vehicle_envelope)
            + speed_mps * map_age_s
            + 0.5 * self._planning.maximum_acceleration_mps2 * map_age_s**2
        )

    def plan(
        self,
        *,
        current: Position3D,
        threat_position_enu: Position3D,
        current_velocity_enu: Position3D,
        static_map: SpatialHashMap,
        map_age_s: float,
        generated_ns: int,
    ) -> IndoorEscapeRoute | None:
        values = (
            current.x,
            current.y,
            current.z,
            threat_position_enu.x,
            threat_position_enu.y,
            threat_position_enu.z,
            current_velocity_enu.x,
            current_velocity_enu.y,
            current_velocity_enu.z,
            map_age_s,
        )
        if not all(isfinite(value) for value in values) or map_age_s < 0.0:
            raise ValueError("route planning state must be finite")
        if generated_ns < 0:
            raise ValueError("route timestamp cannot be negative")

        away_x = current.x - threat_position_enu.x
        away_y = current.y - threat_position_enu.y
        away_norm = hypot(away_x, away_y)
        if away_norm <= 1e-6:
            return None
        away_x /= away_norm
        away_y /= away_norm
        speed = sqrt(
            current_velocity_enu.x**2
            + current_velocity_enu.y**2
            + current_velocity_enu.z**2
        )
        clearance = self.required_clearance_m(speed, map_age_s)
        start = static_map.cell_key(current)
        layer = start[2]
        free_cells = {
            key
            for key in static_map.known_free_cell_keys
            if key[2] == layer and not static_map.is_cell_occupied(key)
        }
        # A route through unknown space is not inferred from sparse endpoints.
        if start not in free_cells:
            return None
        blocked_xy = self._inflated_obstacle_cells(
            static_map, current.z, clearance
        )

        start_threat_distance = _distance(current, threat_position_enu)
        traversable_cache: dict[GridKey, bool] = {}

        def point_for(key: GridKey) -> Position3D:
            center = static_map.cell_center(key)
            # The search is 2.5D: x/y come from the grid, altitude stays fixed.
            return Position3D(center.x, center.y, current.z)

        def traversable(key: GridKey) -> bool:
            cached = traversable_cache.get(key)
            if cached is not None:
                return cached
            point = point_for(key)
            allowed = (
                key in free_cells
                and hypot(point.x - current.x, point.y - current.y)
                <= self._planning.escape_route_search_radius_m
                and self._geofence.contains(point)
                # The continuous vehicle position and its voxel center can
                # differ by half a cell diagonal.  Always admit the actual
                # start cell; otherwise that harmless quantization can make a
                # feasible wall detour disappear before search even begins.
                and (
                    key == start
                    or _distance(point, threat_position_enu) + 0.10
                    >= start_threat_distance
                )
                and (key[0], key[1]) not in blocked_xy
            )
            traversable_cache[key] = allowed
            return allowed

        if (
            not static_map.is_known_free(current)
            or static_map.nearest_distance(current, clearance) < clearance
            or not traversable(start)
        ):
            return None

        costs: dict[GridKey, float] = {start: 0.0}
        parents: dict[GridKey, GridKey] = {}
        queue: list[tuple[float, GridKey]] = [(0.0, start)]
        best: GridKey | None = None
        best_score = -inf
        expanded = 0
        while queue and expanded < self._planning.escape_route_maximum_expansions:
            cost, key = heappop(queue)
            if cost != costs.get(key):
                continue
            expanded += 1
            point = point_for(key)
            gain = _distance(point, threat_position_enu) - start_threat_distance
            away_progress = (
                (point.x - current.x) * away_x + (point.y - current.y) * away_y
            )
            if gain >= self._planning.escape_route_minimum_gain_m:
                # Threat separation dominates, with a mild preference for the
                # original away direction and shorter paths when scores tie.
                score = 4.0 * gain + away_progress - 0.05 * cost
                if score > best_score:
                    best = key
                    best_score = score

            for dx, dy in self._NEIGHBORS:
                neighbor = (key[0] + dx, key[1] + dy, layer)
                if not traversable(neighbor):
                    continue
                if dx and dy:
                    # Do not squeeze diagonally through two touching walls or
                    # unknown cells.
                    if not traversable((key[0] + dx, key[1], layer)):
                        continue
                    if not traversable((key[0], key[1] + dy, layer)):
                        continue
                step = static_map.voxel_size_m * (sqrt(2.0) if dx and dy else 1.0)
                new_cost = cost + step
                if new_cost + 1e-9 >= costs.get(neighbor, inf):
                    continue
                costs[neighbor] = new_cost
                parents[neighbor] = key
                heappush(queue, (new_cost, neighbor))

        if best is None:
            return None
        keys = [best]
        while keys[-1] != start:
            keys.append(parents[keys[-1]])
        keys.reverse()
        raw_points = (current,) + tuple(point_for(key) for key in keys[1:])
        shortened = self._shorten(raw_points, static_map, blocked_xy)
        waypoint = self._next_waypoint(shortened)
        if _distance(waypoint, current) <= static_map.voxel_size_m * 0.25:
            return None
        return IndoorEscapeRoute(
            generated_monotonic_ns=generated_ns,
            points=shortened,
            next_waypoint_enu=waypoint,
            goal_enu=shortened[-1],
            required_clearance_m=clearance,
            expanded_cells=expanded,
        )

    def plan_to_goal(
        self,
        *,
        current: Position3D,
        goal_enu: Position3D,
        current_velocity_enu: Position3D,
        static_map: SpatialHashMap,
        map_age_s: float,
        generated_ns: int,
    ) -> IndoorEscapeRoute | None:
        """Find a known-free local route toward a saved recovery reference.

        If the reference is inside the rolling map and connected, it is used
        directly. Otherwise the search returns the reachable local cell that
        makes the most progress toward it. The route may detour away from the
        goal internally, which lets it leave U-shaped and corridor obstacles.
        """

        values = (
            current.x,
            current.y,
            current.z,
            goal_enu.x,
            goal_enu.y,
            goal_enu.z,
            current_velocity_enu.x,
            current_velocity_enu.y,
            current_velocity_enu.z,
            map_age_s,
        )
        if not all(isfinite(value) for value in values) or map_age_s < 0.0:
            raise ValueError("recovery route planning state must be finite")
        if generated_ns < 0:
            raise ValueError("route timestamp cannot be negative")

        speed = sqrt(
            current_velocity_enu.x**2
            + current_velocity_enu.y**2
            + current_velocity_enu.z**2
        )
        clearance = self.required_clearance_m(speed, map_age_s)
        start = static_map.cell_key(current)
        layer = start[2]
        free_cells = {
            key
            for key in static_map.known_free_cell_keys
            if key[2] == layer and not static_map.is_cell_occupied(key)
        }
        if start not in free_cells:
            return None
        blocked_xy = self._inflated_obstacle_cells(
            static_map, current.z, clearance
        )

        def point_for(key: GridKey) -> Position3D:
            center = static_map.cell_center(key)
            return Position3D(center.x, center.y, current.z)

        traversable_cache: dict[GridKey, bool] = {}

        def traversable(key: GridKey) -> bool:
            cached = traversable_cache.get(key)
            if cached is not None:
                return cached
            point = point_for(key)
            allowed = (
                key in free_cells
                and hypot(point.x - current.x, point.y - current.y)
                <= self._planning.escape_route_search_radius_m
                and self._geofence.contains(point)
                and (key[0], key[1]) not in blocked_xy
            )
            traversable_cache[key] = allowed
            return allowed

        if (
            not static_map.is_known_free(current)
            or static_map.nearest_distance(current, clearance) < clearance
            or not traversable(start)
        ):
            return None

        reference_key = static_map.cell_key(goal_enu)
        exact_reference_is_available = (
            reference_key[2] == layer
            and traversable(reference_key)
            and static_map.is_known_free(goal_enu)
            and self._segment_is_safe(
                point_for(reference_key), goal_enu, static_map, blocked_xy
            )
        )
        starting_distance = _distance(current, goal_enu)
        minimum_progress = min(
            static_map.voxel_size_m * 0.5,
            starting_distance * 0.25,
        )
        costs: dict[GridKey, float] = {start: 0.0}
        parents: dict[GridKey, GridKey] = {}
        queue: list[tuple[float, GridKey]] = [(0.0, start)]
        best: GridKey | None = None
        best_score = -inf
        expanded = 0
        while queue and expanded < self._planning.escape_route_maximum_expansions:
            cost, key = heappop(queue)
            if cost != costs.get(key):
                continue
            expanded += 1
            point = point_for(key)
            progress = starting_distance - _distance(point, goal_enu)
            if progress >= minimum_progress:
                score = 4.0 * progress - 0.05 * cost
                if score > best_score:
                    best = key
                    best_score = score
            if exact_reference_is_available and key == reference_key:
                best = key
                break

            for dx, dy in self._NEIGHBORS:
                neighbor = (key[0] + dx, key[1] + dy, layer)
                if not traversable(neighbor):
                    continue
                if dx and dy:
                    if not traversable((key[0] + dx, key[1], layer)):
                        continue
                    if not traversable((key[0], key[1] + dy, layer)):
                        continue
                step = static_map.voxel_size_m * (sqrt(2.0) if dx and dy else 1.0)
                new_cost = cost + step
                if new_cost + 1e-9 >= costs.get(neighbor, inf):
                    continue
                costs[neighbor] = new_cost
                parents[neighbor] = key
                heappush(queue, (new_cost, neighbor))

        if best is None:
            return None
        keys = [best]
        while keys[-1] != start:
            keys.append(parents[keys[-1]])
        keys.reverse()
        route_points = [current]
        route_points.extend(point_for(key) for key in keys[1:])
        if best == reference_key and _distance(route_points[-1], goal_enu) > 1e-6:
            route_points.append(goal_enu)
        shortened = self._shorten(tuple(route_points), static_map, blocked_xy)
        if len(shortened) < 2:
            return None
        waypoint = self._next_waypoint(shortened)
        if _distance(waypoint, current) <= static_map.voxel_size_m * 0.25:
            return None
        return IndoorEscapeRoute(
            generated_monotonic_ns=generated_ns,
            points=shortened,
            next_waypoint_enu=waypoint,
            goal_enu=shortened[-1],
            required_clearance_m=clearance,
            expanded_cells=expanded,
        )

    @staticmethod
    def _inflated_obstacle_cells(
        static_map: SpatialHashMap,
        altitude_m: float,
        clearance_m: float,
    ) -> set[tuple[int, int]]:
        """Project nearby occupied voxels and inflate them once for O(1) search."""

        blocked: set[tuple[int, int]] = set()
        scale = static_map.voxel_size_m
        for obstacle in static_map.occupied_points():
            obstacle_key = static_map.cell_key(obstacle)
            vertical = abs(obstacle.z - altitude_m)
            if vertical >= clearance_m:
                continue
            horizontal_limit = sqrt(max(0.0, clearance_m**2 - vertical**2))
            # Mark an entire route cell if any point inside its horizontal
            # footprint could violate clearance from the obstacle sample.
            inflated_horizontal = horizontal_limit + scale / sqrt(2.0)
            radius = int(ceil(inflated_horizontal / scale))
            for dx in range(-radius, radius + 1):
                x = (obstacle_key[0] + dx) * scale + scale / 2.0
                for dy in range(-radius, radius + 1):
                    y = (obstacle_key[1] + dy) * scale + scale / 2.0
                    if hypot(x - obstacle.x, y - obstacle.y) < inflated_horizontal:
                        blocked.add((obstacle_key[0] + dx, obstacle_key[1] + dy))
        return blocked

    def _segment_is_safe(
        self,
        start: Position3D,
        end: Position3D,
        static_map: SpatialHashMap,
        blocked_xy: set[tuple[int, int]],
    ) -> bool:
        distance = _distance(start, end)
        steps = max(1, int(distance / (static_map.voxel_size_m * 0.25)) + 1)
        for index in range(steps + 1):
            fraction = index / steps
            point = Position3D(
                start.x + (end.x - start.x) * fraction,
                start.y + (end.y - start.y) * fraction,
                start.z + (end.z - start.z) * fraction,
            )
            if not static_map.is_known_free(point):
                return False
            key = static_map.cell_key(point)
            if (key[0], key[1]) in blocked_xy:
                return False
        return True

    def _shorten(
        self,
        points: tuple[Position3D, ...],
        static_map: SpatialHashMap,
        blocked_xy: set[tuple[int, int]],
    ) -> tuple[Position3D, ...]:
        if len(points) <= 2:
            return points
        result = [points[0]]
        anchor = 0
        while anchor < len(points) - 1:
            visible = anchor + 1
            for candidate in range(anchor + 2, len(points)):
                if self._segment_is_safe(
                    points[anchor], points[candidate], static_map, blocked_xy
                ):
                    visible = candidate
            result.append(points[visible])
            anchor = visible
        return tuple(result)

    def _next_waypoint(self, route: tuple[Position3D, ...]) -> Position3D:
        # The action chunk is a single continuous segment, not a polyline.
        # Therefore it may only advance along the first line-of-sight segment;
        # a later replan turns the next corner.
        current, target = route[0], route[1]
        segment = _distance(current, target)
        if segment <= self._planning.escape_route_waypoint_lookahead_m:
            return target
        fraction = self._planning.escape_route_waypoint_lookahead_m / segment
        return Position3D(
            current.x + (target.x - current.x) * fraction,
            current.y + (target.y - current.y) * fraction,
            current.z + (target.z - current.z) * fraction,
        )
