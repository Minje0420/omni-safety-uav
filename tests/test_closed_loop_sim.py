import unittest
from pathlib import Path

from omni_safety.closed_loop_sim import simulate_closed_loop
from omni_safety.config import load_system_config
from omni_safety.models import SafetyState


ROOT = Path(__file__).resolve().parents[1]


class ClosedLoopSimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_system_config(ROOT / "config/system.json")

    def test_nominal_sequence_aborts_stops_and_recovers_reference(self) -> None:
        result = simulate_closed_loop(self.config)
        self.assertEqual(
            result.states_seen,
            (
                SafetyState.NORMAL,
                SafetyState.CAUTION,
                SafetyState.ABORT,
                SafetyState.RECOVERY,
            ),
        )
        self.assertEqual(result.samples[-1].state, SafetyState.NORMAL)
        minimum_x = min(sample.position_enu.x for sample in result.samples)
        # The vehicle must reach the configured safe-distance gate before the
        # clear-hold behavior stops issuing additional escape chunks.
        self.assertLess(
            minimum_x, -0.9 * self.config.planning.safe_distance_step_m
        )
        self.assertGreater(
            minimum_x, -2.0 * self.config.planning.safe_distance_step_m
        )
        self.assertAlmostEqual(result.samples[-1].position_enu.x, 0.0, delta=0.35)
        self.assertTrue(all(sample.map_healthy for sample in result.samples))
        rates = {sample.detection_rate_hz for sample in result.samples}
        self.assertEqual(rates, {2.0, 5.0, 10.0})
        dispatched_by_rate = {
            rate: sum(
                sample.detection_dispatched and sample.detection_rate_hz == rate
                for sample in result.samples
            )
            for rate in rates
        }
        self.assertTrue(all(count > 0 for count in dispatched_by_rate.values()))

    def test_map_outage_holds_position_during_abort(self) -> None:
        result = simulate_closed_loop(
            self.config,
            map_outages=((1.2, 1.8),),
        )
        outage = [
            sample for sample in result.samples if 1.22 <= sample.time_s <= 1.78
        ]
        self.assertTrue(outage)
        self.assertTrue(all(sample.behavior == "FAILSAFE_HOLD" for sample in outage))
        xs = [sample.position_enu.x for sample in outage]
        # A hold request cannot erase inertia.  The acceleration-limited model
        # must stop within a bounded drift instead of teleporting to zero speed.
        stopping_bound = outage[0].speed_mps**2 / (
            2.0 * self.config.vehicle.maximum_braking_deceleration_mps2
        )
        self.assertLess(max(xs) - min(xs), stopping_bound)
        self.assertLess(outage[-1].speed_mps, outage[0].speed_mps)

    def test_remote_dropout_can_cause_caution_but_never_abort(self) -> None:
        result = simulate_closed_loop(
            self.config,
            duration_s=3.0,
            threat_active_until_s=3.0,
            remote_dropout_after_s=0.15,
        )
        self.assertIn(SafetyState.CAUTION, result.states_seen)
        self.assertNotIn(SafetyState.ABORT, result.states_seen)


if __name__ == "__main__":
    unittest.main()
