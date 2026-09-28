import math
import unittest
from pathlib import Path

from omni_safety.config import load_system_config
from omni_safety.flight_guard import (
    FlightCommandGuard,
    ValidatedSafetySetpoint,
    VehicleEstimate,
)
from omni_safety.models import SafetyState
from omni_safety.ports import Position3D


ROOT = Path(__file__).resolve().parents[1]
MS = 1_000_000


class FlightGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        config = load_system_config(ROOT / "config" / "system.json")
        self.guard = FlightCommandGuard(config.flight)
        self.estimate = VehicleEstimate(
            sample_monotonic_ns=950 * MS,
            position_enu=Position3D(1.0, 2.0, 3.0),
            velocity_enu=Position3D(0.0, 0.0, 0.0),
            quality=80,
        )

    def candidate(self, **overrides) -> ValidatedSafetySetpoint:
        values = {
            "candidate_id": "safe-1",
            "generated_monotonic_ns": 950 * MS,
            "valid_until_monotonic_ns": 1_100 * MS,
            "position_enu": Position3D(4.0, 5.0, 3.0),
            "velocity_enu": Position3D(0.1, 0.2, 0.0),
            "minimum_obstacle_distance_m": 3.0,
            "minimum_person_distance_m": 8.0,
            "dynamic_collision_probability": 0.01,
            "moves_toward_threat": False,
        }
        values.update(overrides)
        return ValidatedSafetySetpoint(**values)

    def test_valid_abort_setpoint_is_converted_enu_to_ned(self) -> None:
        decision = self.guard.decide(
            now_ns=1_000 * MS,
            state=SafetyState.ABORT,
            offboard_enabled=True,
            estimate=self.estimate,
            safety_setpoint=self.candidate(),
        )
        self.assertEqual(decision.action, "PUBLISH_TRAJECTORY")
        self.assertEqual(decision.setpoint.position_ned, Position3D(5.0, 4.0, -3.0))
        self.assertTrue(math.isnan(decision.setpoint.yaw_ned))

    def test_valid_normal_mission_uses_same_single_output_guard(self) -> None:
        decision = self.guard.decide(
            now_ns=1_000 * MS,
            state=SafetyState.NORMAL,
            offboard_enabled=True,
            estimate=self.estimate,
            mission_setpoint=self.candidate(candidate_id="mission-1"),
        )
        self.assertEqual(decision.action, "PUBLISH_TRAJECTORY")
        self.assertEqual(decision.reason, "validated_mission_setpoint")
        self.assertTrue(decision.publish_offboard_heartbeat)

    def test_missing_normal_mission_setpoint_holds_instead_of_leaving_two_publishers(self) -> None:
        decision = self.guard.decide(
            now_ns=1_000 * MS,
            state=SafetyState.NORMAL,
            offboard_enabled=True,
            estimate=self.estimate,
        )
        self.assertEqual(decision.action, "PUBLISH_HOLD")
        self.assertEqual(decision.reason, "mission_missing_setpoint")

    def test_expired_candidate_falls_back_to_hold(self) -> None:
        decision = self.guard.decide(
            now_ns=1_200 * MS,
            state=SafetyState.ABORT,
            offboard_enabled=True,
            estimate=VehicleEstimate(
                1_150 * MS,
                self.estimate.position_enu,
                self.estimate.velocity_enu,
                80,
            ),
            safety_setpoint=self.candidate(),
        )
        self.assertEqual(decision.action, "PUBLISH_HOLD")
        self.assertEqual(decision.reason, "expired_safety_setpoint")

    def test_clearance_violation_falls_back_to_hold(self) -> None:
        decision = self.guard.decide(
            now_ns=1_000 * MS,
            state=SafetyState.ABORT,
            offboard_enabled=True,
            estimate=self.estimate,
            safety_setpoint=self.candidate(minimum_person_distance_m=2.0),
        )
        self.assertEqual(decision.action, "PUBLISH_HOLD")
        self.assertEqual(decision.reason, "person_clearance_violation")

    def test_stale_odometry_releases_offboard_heartbeat_for_px4_failsafe(self) -> None:
        decision = self.guard.decide(
            now_ns=2_000 * MS,
            state=SafetyState.CAUTION,
            offboard_enabled=True,
            estimate=self.estimate,
            safety_setpoint=None,
        )
        self.assertEqual(decision.action, "FAILSAFE_RELEASE")
        self.assertFalse(decision.publish_offboard_heartbeat)

    def test_no_command_is_published_outside_offboard(self) -> None:
        decision = self.guard.decide(
            now_ns=1_000 * MS,
            state=SafetyState.ABORT,
            offboard_enabled=False,
            estimate=self.estimate,
            safety_setpoint=self.candidate(),
        )
        self.assertEqual(decision.action, "NO_PUBLISH")
        self.assertFalse(decision.publish_offboard_heartbeat)

    def test_operator_authorization_prestreams_only_heartbeat(self) -> None:
        decision = self.guard.decide(
            now_ns=1_000 * MS,
            state=SafetyState.NORMAL,
            offboard_enabled=False,
            offboard_authorized=True,
            estimate=VehicleEstimate(
                self.estimate.sample_monotonic_ns,
                self.estimate.position_enu,
                self.estimate.velocity_enu,
                0,
            ),
            mission_setpoint=self.candidate(candidate_id="mission-1"),
        )
        self.assertEqual(decision.action, "PUBLISH_HEARTBEAT")
        self.assertIsNone(decision.setpoint)
        self.assertTrue(decision.publish_offboard_heartbeat)

    def test_stale_odometry_blocks_authorized_prestream(self) -> None:
        decision = self.guard.decide(
            now_ns=2_000 * MS,
            state=SafetyState.NORMAL,
            offboard_enabled=False,
            offboard_authorized=True,
            estimate=self.estimate,
        )
        self.assertEqual(decision.action, "FAILSAFE_RELEASE")
        self.assertFalse(decision.publish_offboard_heartbeat)


if __name__ == "__main__":
    unittest.main()
