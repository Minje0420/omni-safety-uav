import unittest
from pathlib import Path

from omni_safety.config import load_system_config
from omni_safety.models import PerceptionFreshness, RiskAssessment, SafetyState
from omni_safety.state_machine import SafetyInputs, SafetyStateMachine


ROOT = Path(__file__).resolve().parents[1]
MS = 1_000_000


def risk(
    danger: float,
    caution: float,
    action: float,
    alignment: float,
    association: float = 0.90,
) -> RiskAssessment:
    return RiskAssessment(
        track_id="person-1",
        danger_score=danger,
        caution_score=caution,
        action_evidence=action,
        alignment_evidence=alignment,
        association_evidence=association,
        freshness=PerceptionFreshness.FRESH,
        observation_age_ms=100.0,
        threat_azimuth_rad=0.0,
        threat_elevation_rad=0.0,
        components={},
    )


HIGH = risk(0.90, 0.90, 0.90, 0.90)
CLEAR = risk(0.10, 0.10, 0.05, 0.05)


class StateMachineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_system_config(ROOT / "config" / "system.json")
        self.machine = SafetyStateMachine(self.config.risk, self.config.flight)

    def test_single_frame_cannot_enter_abort(self) -> None:
        decision = self.machine.update(
            0, SafetyInputs(HIGH, PerceptionFreshness.FRESH)
        )
        self.assertEqual(decision.state, SafetyState.NORMAL)

    def test_sustained_fresh_evidence_enters_caution_then_abort(self) -> None:
        inputs = SafetyInputs(HIGH, PerceptionFreshness.FRESH)
        self.machine.update(0, inputs)
        caution = self.machine.update(200 * MS, inputs)
        self.assertEqual(caution.state, SafetyState.CAUTION)
        self.machine.update(201 * MS, inputs)
        abort = self.machine.update(801 * MS, inputs)
        self.assertEqual(abort.state, SafetyState.ABORT)
        self.assertEqual(abort.behavior, "SAFE_DISTANCE")

    def test_stale_perception_only_enters_caution(self) -> None:
        inputs = SafetyInputs(None, PerceptionFreshness.EXPIRED)
        self.machine.update(0, inputs)
        decision = self.machine.update(10_000 * MS, inputs)
        self.assertEqual(decision.state, SafetyState.CAUTION)
        self.assertNotEqual(decision.state, SafetyState.ABORT)

    def test_each_required_directed_firearm_signal_blocks_abort_when_missing(self) -> None:
        cases = {
            "carrying_not_aiming": risk(0.95, 0.95, 0.0, 0.95, association=0.95),
            "aiming_away_from_uav": risk(0.95, 0.95, 0.95, 0.0, association=0.95),
            "pointing_without_firearm": risk(0.95, 0.95, 0.95, 0.95, association=0.0),
        }
        for name, evidence in cases.items():
            with self.subTest(name=name):
                machine = SafetyStateMachine(self.config.risk, self.config.flight)
                inputs = SafetyInputs(evidence, PerceptionFreshness.FRESH)
                machine.update(0, inputs)
                machine.update(200 * MS, inputs)
                machine.update(201 * MS, inputs)
                decision = machine.update(2_000 * MS, inputs)
                self.assertEqual(decision.state, SafetyState.CAUTION)

    def test_abort_motion_is_blocked_when_navigation_is_unhealthy(self) -> None:
        inputs = SafetyInputs(
            HIGH,
            PerceptionFreshness.FRESH,
            odometry_healthy=True,
            map_healthy=False,
            planner_ready=True,
        )
        self.machine.update(0, inputs)
        self.assertEqual(self.machine.state, SafetyState.CAUTION)
        self.machine.update(1 * MS, inputs)
        decision = self.machine.update(601 * MS, inputs)
        self.assertEqual(decision.state, SafetyState.ABORT)
        self.assertEqual(decision.behavior, "FAILSAFE_HOLD")

    def test_real_flight_recovery_requires_operator(self) -> None:
        high = SafetyInputs(HIGH, PerceptionFreshness.FRESH, simulation=False)
        self.machine.update(0, high)
        self.machine.update(200 * MS, high)
        self.machine.update(201 * MS, high)
        self.machine.update(801 * MS, high)
        self.assertEqual(self.machine.state, SafetyState.ABORT)

        clear_without_operator = SafetyInputs(
            CLEAR,
            PerceptionFreshness.FRESH,
            simulation=False,
            operator_recovery_authorized=False,
        )
        self.machine.update(1_000 * MS, clear_without_operator)
        decision = self.machine.update(10_000 * MS, clear_without_operator)
        self.assertEqual(decision.state, SafetyState.ABORT)

        clear_with_operator = SafetyInputs(
            CLEAR,
            PerceptionFreshness.FRESH,
            simulation=False,
            operator_recovery_authorized=True,
            abort_safe_distance_achieved=True,
        )
        self.machine.update(10_001 * MS, clear_with_operator)
        decision = self.machine.update(13_001 * MS, clear_with_operator)
        self.assertEqual(decision.state, SafetyState.RECOVERY)

    def test_recovery_returns_to_normal_after_settling(self) -> None:
        high = SafetyInputs(HIGH, PerceptionFreshness.FRESH)
        self.machine.update(0, high)
        self.machine.update(200 * MS, high)
        self.machine.update(201 * MS, high)
        self.machine.update(801 * MS, high)
        clear = SafetyInputs(
            CLEAR,
            PerceptionFreshness.FRESH,
            abort_safe_distance_achieved=True,
        )
        self.machine.update(900 * MS, clear)
        self.machine.update(3_900 * MS, clear)
        self.assertEqual(self.machine.state, SafetyState.RECOVERY)

        settled = SafetyInputs(
            CLEAR,
            PerceptionFreshness.FRESH,
            recovery_position_error_m=0.1,
            vehicle_settled=True,
        )
        self.machine.update(4_000 * MS, settled)
        decision = self.machine.update(5_500 * MS, settled)
        self.assertEqual(decision.state, SafetyState.NORMAL)

    def test_abort_cannot_recover_before_safe_distance_is_achieved(self) -> None:
        high = SafetyInputs(HIGH, PerceptionFreshness.FRESH)
        self.machine.update(0, high)
        self.machine.update(200 * MS, high)
        self.machine.update(201 * MS, high)
        self.machine.update(801 * MS, high)
        clear_too_close = SafetyInputs(CLEAR, PerceptionFreshness.FRESH)
        self.machine.update(900 * MS, clear_too_close)
        decision = self.machine.update(10_000 * MS, clear_too_close)
        self.assertEqual(decision.state, SafetyState.ABORT)

        clear_at_distance = SafetyInputs(
            CLEAR,
            PerceptionFreshness.FRESH,
            abort_safe_distance_achieved=True,
        )
        self.machine.update(10_001 * MS, clear_at_distance)
        decision = self.machine.update(13_001 * MS, clear_at_distance)
        self.assertEqual(decision.state, SafetyState.RECOVERY)

    def test_abort_holds_after_safe_distance_while_clear_timer_runs(self) -> None:
        high = SafetyInputs(HIGH, PerceptionFreshness.FRESH)
        self.machine.update(0, high)
        self.machine.update(200 * MS, high)
        self.machine.update(201 * MS, high)
        self.machine.update(801 * MS, high)
        clear_at_distance = SafetyInputs(
            CLEAR,
            PerceptionFreshness.FRESH,
            abort_safe_distance_achieved=True,
        )
        decision = self.machine.update(900 * MS, clear_at_distance)
        self.assertEqual(decision.state, SafetyState.ABORT)
        self.assertEqual(decision.behavior, "HOLD_AND_ALERT")


if __name__ == "__main__":
    unittest.main()
