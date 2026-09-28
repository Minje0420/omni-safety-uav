import importlib.util
import unittest
from pathlib import Path

from omni_safety.closed_loop_sim import simulate_closed_loop
from omni_safety.config import load_system_config
from omni_safety.ports import Position3D


ROOT = Path(__file__).resolve().parents[1]
MANISKILL_AVAILABLE = importlib.util.find_spec("mani_skill") is not None


@unittest.skipUnless(MANISKILL_AVAILABLE, "ManiSkill is tested in its conda environment")
class ManiSkillSimulationTests(unittest.TestCase):
    def test_closed_loop_has_no_physics_contact_and_recovers(self) -> None:
        from omni_safety.maniskill_sim import ManiSkillWorld

        config = load_system_config(ROOT / "config/system.json")
        with ManiSkillWorld(control_hz=config.loops.base_control_hz) as world:
            result = simulate_closed_loop(
                config,
                duration_s=24.0,
                obstacles=(Position3D(-3.0, 1.5, 2.0),),
                world=world,
            )
        self.assertEqual(result.simulator_name, "ManiSkill-3.0.1/SAPIEN-3.0.3")
        self.assertEqual(result.physics_collision_count, 0)
        self.assertEqual(result.samples[-1].state.value, "NORMAL")
        self.assertEqual(
            {sample.detection_rate_hz for sample in result.samples},
            {2.0, 5.0, 10.0},
        )


if __name__ == "__main__":
    unittest.main()
