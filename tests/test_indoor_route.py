import unittest
from pathlib import Path

from omni_safety.config import load_system_config
from omni_safety.indoor_route import IndoorEscapeRoutePlanner
from omni_safety.ports import Position3D
from omni_safety.safety_planner import SafetyTrajectorySampler
from omni_safety.trajectory_validation import SpatialHashMap


ROOT = Path(__file__).resolve().parents[1]


class IndoorEscapeRouteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_system_config(ROOT / "config" / "system.json")
        self.planner = IndoorEscapeRoutePlanner(
            self.config.planning,
            self.config.flight,
            self.config.vehicle,
            self.config.mapping,
        )
        self.sampler = SafetyTrajectorySampler(
            self.config.planning,
            self.config.flight,
            self.config.vehicle,
            self.config.mapping,
        )
        self.altitude = 2.25
        self.current = Position3D(0.25, 0.25, self.altitude)
        self.threat = Position3D(6.25, 0.25, self.altitude)

    def building_map(self) -> SpatialHashMap:
        free = tuple(
            Position3D(ix * 0.5 + 0.25, iy * 0.5 + 0.25, self.altitude)
            for ix in range(-18, 5)
            for iy in range(-12, 13)
        )
        # A wall blocks the direct negative-x retreat but has traversable ends.
        wall = tuple(
            Position3D(-2.25, iy * 0.5 + 0.25, self.altitude)
            for iy in range(-4, 5)
        )
        return SpatialHashMap(
            wall,
            voxel_size_m=0.5,
            known_free_points=free,
            enforce_known_free=True,
        )

    def test_route_goes_around_wall_in_known_free_space(self) -> None:
        static_map = self.building_map()
        route = self.planner.plan(
            current=self.current,
            threat_position_enu=self.threat,
            current_velocity_enu=Position3D(0.0, 0.0, 0.0),
            static_map=static_map,
            map_age_s=0.0,
            generated_ns=1_000_000_000,
        )
        self.assertIsNotNone(route)
        assert route is not None
        self.assertLess(route.goal_enu.x, -2.25)
        self.assertTrue(any(abs(point.y) > 3.0 for point in route.points))
        self.assertTrue(all(static_map.is_known_free(point) for point in route.points))
        starting_distance = ((self.current.x - self.threat.x) ** 2) ** 0.5
        self.assertGreater(
            ((route.goal_enu.x - self.threat.x) ** 2 + (route.goal_enu.y - self.threat.y) ** 2)
            ** 0.5,
            starting_distance + self.config.planning.escape_route_minimum_gain_m,
        )

    def test_unknown_gap_is_not_used_as_a_shortcut(self) -> None:
        near = tuple(
            Position3D(ix * 0.5 + 0.25, iy * 0.5 + 0.25, self.altitude)
            for ix in range(-2, 2)
            for iy in range(-2, 3)
        )
        disconnected_far = tuple(
            Position3D(ix * 0.5 + 0.25, iy * 0.5 + 0.25, self.altitude)
            for ix in range(-16, -10)
            for iy in range(-2, 3)
        )
        static_map = SpatialHashMap(
            (),
            voxel_size_m=0.5,
            known_free_points=near + disconnected_far,
            enforce_known_free=True,
        )
        route = self.planner.plan(
            current=self.current,
            threat_position_enu=self.threat,
            current_velocity_enu=Position3D(0.0, 0.0, 0.0),
            static_map=static_map,
            map_age_s=0.0,
            generated_ns=1,
        )
        self.assertIsNone(route)

    def test_route_clearance_expands_with_speed_and_map_age(self) -> None:
        stationary = self.planner.required_clearance_m(0.0, 0.02)
        moving = self.planner.required_clearance_m(3.0, 0.02)
        older = self.planner.required_clearance_m(3.0, 0.10)
        self.assertGreater(moving, stationary)
        self.assertGreater(older, moving)

    def test_random_action_chunk_follows_route_and_keeps_center_fallback(self) -> None:
        static_map = self.building_map()
        route = self.planner.plan(
            current=self.current,
            threat_position_enu=self.threat,
            current_velocity_enu=Position3D(0.0, 0.0, 0.0),
            static_map=static_map,
            map_age_s=0.0,
            generated_ns=1_000_000_000,
        )
        assert route is not None
        trajectories = self.sampler.abort_candidates(
            self.current,
            0.0,
            1_000_000_000,
            escape_origin_enu=self.current,
            maneuver_seed=42,
            threat_position_enu=self.threat,
            route_waypoint_enu=route.next_waypoint_enu,
        )
        self.assertEqual(
            len(trajectories), self.config.planning.escape_candidate_count
        )
        self.assertEqual(trajectories[-1].goal_enu, route.next_waypoint_enu)
        self.assertTrue(
            any(item.goal_enu != route.next_waypoint_enu for item in trajectories[:-1])
        )
        selected, validations = self.sampler.validate_and_select(
            trajectories,
            now_ns=1_010_000_000,
            static_map=static_map,
            threat_position_enu=self.threat,
            map_age_s=0.0,
        )
        self.assertIsNotNone(selected, tuple(item.reason for item in validations))

    def test_recovery_route_returns_around_the_same_wall(self) -> None:
        static_map = self.building_map()
        displaced = Position3D(-5.25, 0.25, self.altitude)
        reference = self.current
        route = self.planner.plan_to_goal(
            current=displaced,
            goal_enu=reference,
            current_velocity_enu=Position3D(0.0, 0.0, 0.0),
            static_map=static_map,
            map_age_s=0.0,
            generated_ns=1_000_000_000,
        )
        self.assertIsNotNone(route)
        assert route is not None
        self.assertEqual(route.goal_enu, reference)
        self.assertTrue(any(abs(point.y) > 3.0 for point in route.points))
        trajectories = self.sampler.recovery_candidates(
            displaced,
            reference,
            1_000_000_000,
            route_waypoint_enu=route.next_waypoint_enu,
        )
        selected, validations = self.sampler.validate_and_select(
            trajectories,
            now_ns=1_010_000_000,
            static_map=static_map,
            map_age_s=0.0,
        )
        self.assertIsNotNone(selected, tuple(item.reason for item in validations))

    def test_recovery_route_chunk_propagates_current_inertia(self) -> None:
        raw = self.sampler.recovery_candidates(
            self.current,
            Position3D(-4.0, 0.25, self.altitude),
            1_000_000_000,
            current_velocity_enu=Position3D(1.0, 0.0, 0.0),
            route_waypoint_enu=Position3D(0.25, -3.0, self.altitude),
        )[0]
        delayed_samples = int(
            self.sampler.command_activation_delay_s / raw.point_interval_s
        )
        self.assertGreater(
            max(point.x for point in raw.points[: delayed_samples + 1]),
            self.current.x,
        )
        self.assertEqual(raw.goal_enu, Position3D(0.25, -3.0, self.altitude))


if __name__ == "__main__":
    unittest.main()
