import unittest
from pathlib import Path

from omni_safety.config import load_system_config
from omni_safety.models import SafetyState
from omni_safety.geometry import away_goal, enu_to_ned, flu_to_frd
from omni_safety.ports import (
    CommandArbiter,
    Position3D,
    TrajectoryCandidate,
    select_safe_candidate,
)
from omni_safety.scheduler import DetectionMode, MultiRateScheduler
from omni_safety.safety_planner import (
    SafetyTrajectorySampler,
    validated_setpoint_from_trajectory,
)
from omni_safety.trajectory_validation import (
    AxisAlignedGeofence,
    DynamicPerson,
    RawTrajectory,
    SpatialHashMap,
    TrajectoryValidator,
)


ROOT = Path(__file__).resolve().parents[1]


class SchedulerAndPlannerTests(unittest.TestCase):
    def test_loop_rates_are_independent_at_threat_rate(self) -> None:
        config = load_system_config(ROOT / "config" / "system.json")
        scheduler = MultiRateScheduler(config.loops)
        counts = {"base": 0, "detection": 0, "risk": 0, "avoidance": 0}
        for now_ms in range(1_000):
            due = scheduler.poll(now_ms * 1_000_000, SafetyState.ABORT)
            counts["base"] += due.base_control
            counts["detection"] += due.detection_dispatch
            counts["risk"] += due.risk_evaluation
            counts["avoidance"] += due.avoidance_planning
        self.assertEqual(counts, {"base": 50, "detection": 10, "risk": 50, "avoidance": 30})

    def test_adaptive_detection_rates_follow_safety_context(self) -> None:
        config = load_system_config(ROOT / "config" / "system.json")

        cases = (
            (SafetyState.NORMAL, False, DetectionMode.NORMAL, 2),
            (SafetyState.NORMAL, True, DetectionMode.CANDIDATE, 5),
            (SafetyState.CAUTION, False, DetectionMode.THREAT, 10),
            (SafetyState.ABORT, False, DetectionMode.THREAT, 10),
            (SafetyState.RECOVERY, False, DetectionMode.CANDIDATE, 5),
        )
        for state, candidate, expected_mode, expected_count in cases:
            scheduler = MultiRateScheduler(config.loops)
            decisions = [
                scheduler.poll(
                    now_ms * 1_000_000,
                    state,
                    threat_candidate=candidate,
                )
                for now_ms in range(1_000)
            ]
            self.assertEqual(sum(item.detection_dispatch for item in decisions), expected_count)
            self.assertTrue(all(item.detection_mode is expected_mode for item in decisions))

    def test_detection_escalation_dispatches_immediately(self) -> None:
        config = load_system_config(ROOT / "config" / "system.json")
        scheduler = MultiRateScheduler(config.loops)
        self.assertTrue(scheduler.poll(0, SafetyState.NORMAL).detection_dispatch)
        self.assertFalse(scheduler.poll(100_000_000, SafetyState.NORMAL).detection_dispatch)
        escalated = scheduler.poll(
            120_000_000,
            SafetyState.NORMAL,
            threat_candidate=True,
        )
        self.assertTrue(escalated.detection_dispatch)
        self.assertEqual(escalated.detection_rate_hz, 5.0)

    def test_avoidance_is_inactive_during_normal_operation(self) -> None:
        config = load_system_config(ROOT / "config" / "system.json")
        scheduler = MultiRateScheduler(config.loops)
        for now_ms in range(100):
            due = scheduler.poll(now_ms * 1_000_000, SafetyState.NORMAL)
            self.assertFalse(due.avoidance_planning)

    def test_candidate_filter_enforces_both_clearances(self) -> None:
        point = Position3D(0.0, 0.0, 1.0)
        too_close_to_person = TrajectoryCandidate("person", [point], 3.0, 5.9, 0.0, True)
        too_close_to_wall = TrajectoryCandidate("wall", [point], 1.9, 8.0, 0.0, True)
        valid = TrajectoryCandidate("valid", [point], 2.5, 7.0, 0.01, True)
        selected = select_safe_candidate(
            [too_close_to_person, too_close_to_wall, valid], 2.0, 6.0
        )
        self.assertEqual(selected, valid)

    def test_no_valid_candidate_means_hold(self) -> None:
        invalid = TrajectoryCandidate(
            "invalid", [Position3D(0.0, 0.0, 1.0)], 1.0, 1.0, 0.5, False
        )
        self.assertIsNone(select_safe_candidate([invalid], 2.0, 6.0))

    def test_candidate_moving_toward_threat_is_rejected(self) -> None:
        candidate = TrajectoryCandidate(
            "unsafe-direction",
            [Position3D(0.0, 0.0, 1.0)],
            10.0,
            10.0,
            0.0,
            True,
            moves_toward_threat=True,
        )
        self.assertIsNone(select_safe_candidate([candidate], 2.0, 6.0))

    def test_coordinate_conversions_are_explicit(self) -> None:
        self.assertEqual(enu_to_ned(Position3D(1.0, 2.0, 3.0)), Position3D(2.0, 1.0, -3.0))
        self.assertEqual(flu_to_frd(Position3D(1.0, 2.0, 3.0)), Position3D(1.0, -2.0, -3.0))

    def test_away_goal_preserves_altitude(self) -> None:
        goal = away_goal(Position3D(5.0, 2.0, 3.0), 0.0, 4.0)
        self.assertEqual(goal, Position3D(1.0, 2.0, 3.0))

    def test_arbiter_holds_when_planner_has_no_safe_candidate(self) -> None:
        controller = FakeController(offboard=True)
        arbiter = CommandArbiter(
            controller,
            minimum_obstacle_distance_m=2.0,
            minimum_person_distance_m=6.0,
        )
        result = arbiter.apply("SAFE_DISTANCE", [])
        self.assertEqual(result.command, "HOLD")
        self.assertEqual(controller.commands, ["hold"])

    def test_arbiter_never_publishes_outside_offboard(self) -> None:
        controller = FakeController(offboard=False)
        arbiter = CommandArbiter(
            controller,
            minimum_obstacle_distance_m=2.0,
            minimum_person_distance_m=6.0,
        )
        result = arbiter.apply("HOLD_AND_ALERT")
        self.assertEqual(result.command, "NO_PUBLISH")
        self.assertEqual(controller.commands, [])

    def test_normal_mission_uses_same_validated_arbiter_path(self) -> None:
        controller = FakeController(offboard=True)
        arbiter = CommandArbiter(
            controller,
            minimum_obstacle_distance_m=2.0,
            minimum_person_distance_m=6.0,
        )
        candidate = TrajectoryCandidate(
            "mission", [Position3D(0.0, 0.0, 1.0)], 3.0, 7.0, 0.0, True
        )
        result = arbiter.apply("NORMAL_MISSION", [candidate])
        self.assertEqual(result.command, "TRAJECTORY")
        self.assertEqual(controller.commands, ["mission"])

    def validator(self) -> TrajectoryValidator:
        return TrajectoryValidator(
            minimum_obstacle_distance_m=2.0,
            minimum_person_distance_m=6.0,
            maximum_speed_mps=3.0,
            maximum_acceleration_mps2=6.0,
            maximum_jerk_mps3=10.0,
            maximum_trajectory_age_ms=120.0,
            geofence=AxisAlignedGeofence(
                Position3D(-20.0, -20.0, 0.0), Position3D(20.0, 20.0, 10.0)
            ),
        )

    def trajectory(self, *points: Position3D) -> RawTrajectory:
        return RawTrajectory("candidate", 1_000_000_000, 1.0, points, points[-1])

    def test_static_map_collision_is_independently_rejected(self) -> None:
        trajectory = self.trajectory(Position3D(0, 0, 2), Position3D(1, 0, 2))
        result = self.validator().validate(
            trajectory,
            now_ns=1_050_000_000,
            static_map=SpatialHashMap([Position3D(1.5, 0, 2)]),
        )
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, "obstacle_clearance_violation")

    def test_obstacle_between_sparse_points_is_not_skipped(self) -> None:
        trajectory = RawTrajectory(
            "sparse",
            1_000_000_000,
            1.0,
            (Position3D(0, 0, 2), Position3D(2, 0, 2)),
            Position3D(2, 0, 2),
        )
        result = self.validator().validate(
            trajectory,
            now_ns=1_010_000_000,
            static_map=SpatialHashMap([Position3D(1, 0, 2)]),
        )
        self.assertEqual(result.reason, "obstacle_clearance_violation")

    def test_predicted_person_collision_is_rejected(self) -> None:
        trajectory = self.trajectory(Position3D(0, 0, 2), Position3D(1, 0, 2))
        person = DynamicPerson(
            "p1", Position3D(8, 0, 2), Position3D(-7, 0, 0), 1_000_000_000, 0.5
        )
        result = self.validator().validate(
            trajectory,
            now_ns=1_050_000_000,
            static_map=SpatialHashMap([]),
            people=[person],
        )
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, "person_clearance_violation")

    def test_toward_threat_and_geofence_motion_are_rejected(self) -> None:
        toward = self.validator().validate(
            self.trajectory(Position3D(0, 0, 2), Position3D(1, 0, 2)),
            now_ns=1_050_000_000,
            static_map=SpatialHashMap([]),
            threat_position_enu=Position3D(5, 0, 2),
        )
        outside = self.validator().validate(
            self.trajectory(Position3D(19, 0, 2), Position3D(21, 0, 2)),
            now_ns=1_050_000_000,
            static_map=SpatialHashMap([]),
        )
        self.assertEqual(toward.reason, "toward_threat_motion")
        self.assertEqual(outside.reason, "geofence_violation")

    def test_exact_speed_limit_is_not_rejected_by_roundoff(self) -> None:
        # A diagonal segment has an irrational component representation.  Its
        # reconstructed norm may be a few ulps above the configured hard
        # limit even though the requested physical speed is exactly 3 m/s.
        component = 3.0 / (2.0**0.5)
        trajectory = RawTrajectory(
            "exact-speed-limit",
            1_000_000_000,
            1.0,
            (
                Position3D(0.0, 0.0, 2.0),
                Position3D(component, component, 2.0),
            ),
            Position3D(component, component, 2.0),
        )
        result = self.validator().validate(
            trajectory,
            now_ns=1_010_000_000,
            static_map=SpatialHashMap([]),
        )
        self.assertTrue(result.accepted, result.reason)

    def test_abort_sampler_selects_a_collision_free_side_candidate(self) -> None:
        config = load_system_config(ROOT / "config/system.json")
        sampler = SafetyTrajectorySampler(
            config.planning, config.flight, config.vehicle, config.mapping
        )
        current = Position3D(0, 0, 2)
        trajectories = sampler.abort_candidates(
            current, 0.0, 1_000_000_000, maneuver_seed=17
        )
        # Block one random endpoint; another sampled side must remain usable.
        obstacles = [trajectories[0].goal_enu]
        selected, validations = sampler.validate_and_select(
            trajectories,
            now_ns=1_010_000_000,
            static_map=SpatialHashMap(obstacles),
            threat_position_enu=Position3D(5, 0, 2),
        )
        self.assertIsNotNone(selected)
        self.assertNotEqual(selected.candidate_id, trajectories[0].candidate_id)
        self.assertTrue(any(result.reason == "obstacle_clearance_violation" for result in validations))

    def test_abort_sampler_uses_random_plane_normal_to_escape_axis(self) -> None:
        config = load_system_config(ROOT / "config/system.json")
        sampler = SafetyTrajectorySampler(
            config.planning, config.flight, config.vehicle, config.mapping
        )
        start = Position3D(1, 2, 3)
        trajectories = sampler.abort_candidates(start, 0.0, 10, maneuver_seed=5)
        self.assertEqual(len(trajectories), config.planning.escape_candidate_count)
        for item in trajectories:
            displacement = Position3D(
                item.goal_enu.x - start.x,
                item.goal_enu.y - start.y,
                item.goal_enu.z - start.z,
            )
            self.assertAlmostEqual(displacement.x, -config.planning.safe_distance_step_m)
            self.assertLessEqual(abs(displacement.y), config.planning.escape_transverse_radius_m)
            self.assertLessEqual(abs(displacement.z), config.planning.escape_vertical_radius_m)
        self.assertTrue(any(abs(item.goal_enu.y - start.y) > 0.05 for item in trajectories))

    def test_abort_random_plane_advances_from_current_escape_progress(self) -> None:
        config = load_system_config(ROOT / "config/system.json")
        sampler = SafetyTrajectorySampler(
            config.planning, config.flight, config.vehicle, config.mapping
        )
        origin = Position3D(0, 0, 3)
        current = Position3D(-1.5, 0.4, 3)
        threat = Position3D(10, 0, 3)
        trajectories = sampler.abort_candidates(
            current,
            0.0,
            10,
            escape_origin_enu=origin,
            maneuver_seed=5,
            chunk_index=1,
            threat_position_enu=threat,
        )
        expected_plane_x = current.x - config.planning.safe_distance_step_m
        for item in trajectories:
            self.assertAlmostEqual(item.goal_enu.x, expected_plane_x)
            self.assertLess(item.goal_enu.x, current.x)

    def test_threat_coordinate_defines_ray_through_abort_origin(self) -> None:
        config = load_system_config(ROOT / "config/system.json")
        sampler = SafetyTrajectorySampler(
            config.planning, config.flight, config.vehicle, config.mapping
        )
        origin = Position3D(1, 1, 3)
        threat = Position3D(1, -9, 3)
        trajectories = sampler.abort_candidates(
            origin,
            0.0,  # Deliberately inconsistent; coordinate must take priority.
            10,
            escape_origin_enu=origin,
            maneuver_seed=8,
            threat_position_enu=threat,
        )
        for item in trajectories:
            self.assertAlmostEqual(
                item.goal_enu.y - origin.y,
                config.planning.safe_distance_step_m,
            )

    def test_coincident_threat_and_abort_origin_produces_no_motion(self) -> None:
        config = load_system_config(ROOT / "config/system.json")
        sampler = SafetyTrajectorySampler(
            config.planning, config.flight, config.vehicle, config.mapping
        )
        origin = Position3D(1, 1, 3)
        self.assertEqual(
            sampler.abort_candidates(
                origin,
                0.0,
                10,
                escape_origin_enu=origin,
                threat_position_enu=origin,
            ),
            (),
        )

    def test_abort_chunks_are_seeded_but_change_with_chunk_index(self) -> None:
        config = load_system_config(ROOT / "config/system.json")
        sampler = SafetyTrajectorySampler(
            config.planning, config.flight, config.vehicle, config.mapping
        )
        first = sampler.abort_candidates(
            Position3D(0, 0, 3), 0.0, 1_000_000_000, maneuver_seed=11
        )[0]
        repeated = sampler.abort_candidates(
            Position3D(0, 0, 3), 0.0, 1_000_000_000, maneuver_seed=11
        )[0]
        different = sampler.abort_candidates(
            Position3D(0, 0, 3), 0.0, 1_000_000_000, maneuver_seed=12
        )[0]
        next_chunk = sampler.abort_candidates(
            Position3D(0, 0, 3),
            0.0,
            1_100_000_000,
            maneuver_seed=11,
            chunk_index=1,
        )[0]
        self.assertEqual(first.points, repeated.points)
        self.assertNotEqual(first.points[1:-1], different.points[1:-1])
        self.assertNotEqual(first.points[1:-1], next_chunk.points[1:-1])
        self.assertTrue(any(abs(point.y) > 0.05 for point in first.points[1:-1]))
        self.assertLess(first.points[-1].x, first.points[0].x)
        self.assertEqual(first.points[0], Position3D(0, 0, 3))
        self.assertEqual(first.points[-1], first.goal_enu)

    def test_random_abort_chunk_still_passes_dynamics_validation(self) -> None:
        config = load_system_config(ROOT / "config/system.json")
        sampler = SafetyTrajectorySampler(
            config.planning, config.flight, config.vehicle, config.mapping
        )
        raw = sampler.abort_candidates(
            Position3D(0, 0, 3), 0.0, 1_000_000_000, maneuver_seed=42
        )[0]
        selected, validations = sampler.validate_and_select(
            [raw],
            now_ns=1_010_000_000,
            static_map=SpatialHashMap([]),
            people=[
                DynamicPerson(
                    "p1",
                    Position3D(10, 0, 3),
                    Position3D(0, 0, 0),
                    1_010_000_000,
                    0.75,
                )
            ],
            threat_position_enu=Position3D(10, 0, 3),
        )
        self.assertIsNotNone(selected, validations[0].reason)
        terminal_step_speed = (
            (
                (raw.points[-1].x - raw.points[-2].x) ** 2
                + (raw.points[-1].y - raw.points[-2].y) ** 2
                + (raw.points[-1].z - raw.points[-2].z) ** 2
            )
            ** 0.5
            / raw.point_interval_s
        )
        self.assertLess(terminal_step_speed, 0.05)

    def test_abort_chunk_propagates_inertia_during_activation_delay(self) -> None:
        config = load_system_config(ROOT / "config/system.json")
        sampler = SafetyTrajectorySampler(
            config.planning, config.flight, config.vehicle, config.mapping
        )
        raw = sampler.abort_candidates(
            Position3D(0, 0, 3),
            0.0,
            10,
            current_velocity_enu=Position3D(2.0, 0.0, 0.0),
            maneuver_seed=3,
        )[0]
        delayed_samples = int(
            sampler.command_activation_delay_s / raw.point_interval_s
        )
        self.assertGreater(max(point.x for point in raw.points[: delayed_samples + 1]), 0.1)
        self.assertLess(raw.goal_enu.x, 0.0)

    def test_inertial_bridge_into_wall_rejects_every_random_endpoint(self) -> None:
        config = load_system_config(ROOT / "config/system.json")
        sampler = SafetyTrajectorySampler(
            config.planning, config.flight, config.vehicle, config.mapping
        )
        trajectories = sampler.abort_candidates(
            Position3D(0, 0, 3),
            0.0,
            1_000_000_000,
            current_velocity_enu=Position3D(2.0, 0.0, 0.0),
            maneuver_seed=9,
        )
        selected, validations = sampler.validate_and_select(
            trajectories,
            now_ns=1_010_000_000,
            static_map=SpatialHashMap((Position3D(2.1, 0, 3),), 0.5),
            threat_position_enu=Position3D(10, 0, 3),
        )
        self.assertIsNone(selected)
        self.assertTrue(
            all(item.reason == "obstacle_clearance_violation" for item in validations)
        )

    def test_map_age_expands_wall_exclusion_in_closing_direction(self) -> None:
        trajectory = RawTrajectory(
            "latency",
            1_000_000_000,
            1.0,
            (Position3D(0, 0, 2), Position3D(1, 0, 2)),
            Position3D(1, 0, 2),
        )
        wall = SpatialHashMap((Position3D(3.1, 0, 2),), 0.5)
        fresh = self.validator().validate(
            trajectory, now_ns=1_010_000_000, static_map=wall, map_age_s=0.0
        )
        delayed = self.validator().validate(
            trajectory, now_ns=1_010_000_000, static_map=wall, map_age_s=0.2
        )
        self.assertTrue(fresh.accepted)
        self.assertEqual(delayed.reason, "obstacle_clearance_violation")

    def test_unknown_space_is_rejected_when_map_enforces_known_free(self) -> None:
        trajectory = self.trajectory(Position3D(0, 0, 2), Position3D(1, 0, 2))
        unknown = self.validator().validate(
            trajectory,
            now_ns=1_010_000_000,
            static_map=SpatialHashMap([], enforce_known_free=True),
        )
        free_points = tuple(
            Position3D(index * 0.25, 0.0, 2.0) for index in range(5)
        )
        known = self.validator().validate(
            trajectory,
            now_ns=1_010_000_000,
            static_map=SpatialHashMap(
                [],
                voxel_size_m=0.5,
                known_free_points=free_points,
                enforce_known_free=True,
            ),
        )
        self.assertEqual(unknown.reason, "unknown_space_violation")
        self.assertTrue(known.accepted)

    def test_recovery_is_broken_into_bounded_segments(self) -> None:
        config = load_system_config(ROOT / "config/system.json")
        sampler = SafetyTrajectorySampler(
            config.planning, config.flight, config.vehicle, config.mapping
        )
        raw = sampler.recovery_candidate(
            Position3D(0, 0, 2), Position3D(20, 0, 2), 1_000_000_000
        )
        self.assertAlmostEqual(raw.goal_enu.x, config.planning.safe_distance_step_m)

    def test_recovery_offers_map_validated_side_detours(self) -> None:
        config = load_system_config(ROOT / "config/system.json")
        sampler = SafetyTrajectorySampler(
            config.planning, config.flight, config.vehicle, config.mapping
        )
        candidates = sampler.recovery_candidates(
            Position3D(-4.0, 2.0, 2.0), Position3D(0.0, 0.0, 2.0), 1_000
        )
        self.assertEqual(len(candidates), 3)
        self.assertNotEqual(candidates[0].goal_enu, candidates[1].goal_enu)
        self.assertNotEqual(candidates[0].goal_enu, candidates[2].goal_enu)
        selected, validations = sampler.validate_and_select(
            candidates,
            now_ns=1_000,
            static_map=SpatialHashMap((Position3D(-2.5, 0.0, 2.0),), 0.5),
        )
        self.assertIsNotNone(selected)
        self.assertTrue(any(result.accepted for result in validations[1:]))

    def test_validated_path_becomes_a_short_lived_lookahead_setpoint(self) -> None:
        config = load_system_config(ROOT / "config/system.json")
        sampler = SafetyTrajectorySampler(
            config.planning, config.flight, config.vehicle, config.mapping
        )
        raw = sampler.abort_candidates(Position3D(0, 0, 3), 0.0, 1_000_000_000)[0]
        selected, _ = sampler.validate_and_select(
            [raw],
            now_ns=1_010_000_000,
            static_map=SpatialHashMap([]),
            people=[
                DynamicPerson(
                    "p1",
                    Position3D(10, 0, 3),
                    Position3D(0, 0, 0),
                    1_010_000_000,
                    0.75,
                )
            ],
            threat_position_enu=Position3D(10, 0, 3),
        )
        self.assertIsNotNone(selected)
        setpoint = validated_setpoint_from_trajectory(
            raw,
            selected,
            validated_monotonic_ns=1_010_000_000,
            valid_for_ms=120.0,
            lookahead_s=0.25,
        )
        later = validated_setpoint_from_trajectory(
            raw,
            selected,
            validated_monotonic_ns=1_020_000_000,
            valid_for_ms=120.0,
            lookahead_s=0.25,
            trajectory_elapsed_s=0.4,
        )
        self.assertLess(setpoint.position_enu.x, 0.0)
        self.assertLess(setpoint.velocity_enu.x, 0.0)
        self.assertLess(later.position_enu.x, setpoint.position_enu.x)
        self.assertEqual(setpoint.valid_until_monotonic_ns, 1_130_000_000)

    def test_setpoint_rejects_candidate_from_another_raw_path(self) -> None:
        raw = self.trajectory(Position3D(0, 0, 2), Position3D(1, 0, 2))
        candidate = TrajectoryCandidate(
            "other", raw.points, 10.0, 10.0, 0.0, True
        )
        with self.assertRaisesRegex(ValueError, "does not correspond"):
            validated_setpoint_from_trajectory(
                raw,
                candidate,
                validated_monotonic_ns=1_000_000_000,
                valid_for_ms=120.0,
                lookahead_s=0.25,
            )


class FakeController:
    def __init__(self, offboard: bool) -> None:
        self.offboard = offboard
        self.commands: list[str] = []

    def offboard_enabled(self) -> bool:
        return self.offboard

    def publish_hold(self) -> None:
        self.commands.append("hold")

    def publish_trajectory(self, candidate: TrajectoryCandidate) -> None:
        self.commands.append(candidate.candidate_id)


if __name__ == "__main__":
    unittest.main()
