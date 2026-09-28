import unittest
from dataclasses import replace
from pathlib import Path

from omni_safety.config import load_system_config
from omni_safety.latency_safety import estimate_latency_safety_envelope


ROOT = Path(__file__).resolve().parents[1]


class LatencySafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_system_config(ROOT / "config/system.json")

    def estimate(self, vehicle, speed):
        return estimate_latency_safety_envelope(
            vehicle=vehicle,
            mapping=self.config.mapping,
            flight=self.config.flight,
            planning=self.config.planning,
            current_speed_mps=speed,
        )

    def test_active_profile_includes_full_latency_and_braking(self) -> None:
        result = self.estimate(
            self.config.vehicle, self.config.vehicle.maximum_speed_mps
        )
        self.assertAlmostEqual(result.total_latency_s, 0.22)
        self.assertGreater(result.distance_during_latency_m, 0.0)
        self.assertGreater(result.braking_distance_m, 0.0)
        self.assertGreater(
            result.required_obstacle_distance_m,
            self.config.flight.minimum_obstacle_distance_m,
        )

    def test_40_mps_profile_exposes_large_clearance_requirement(self) -> None:
        high_speed = replace(
            self.config.vehicle,
            profile_id="test-40mps",
            maximum_speed_mps=40.0,
            maximum_acceleration_mps2=15.0,
            maximum_braking_deceleration_mps2=12.0,
        )
        result = self.estimate(high_speed, 40.0)
        self.assertGreater(result.distance_during_latency_m, 8.0)
        self.assertGreater(result.braking_distance_m, 60.0)
        self.assertGreater(result.required_obstacle_distance_m, 70.0)

    def test_speed_outside_active_profile_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "active vehicle profile"):
            self.estimate(self.config.vehicle, 40.0)


if __name__ == "__main__":
    unittest.main()
