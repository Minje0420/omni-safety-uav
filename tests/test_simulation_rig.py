import json
import tempfile
import unittest
from pathlib import Path

from omni_safety.simulation_rig import load_simulation_camera_rig


ROOT = Path(__file__).resolve().parents[1]


class SimulationCameraRigTests(unittest.TestCase):
    def test_default_rig_is_underbody_and_downward_facing(self) -> None:
        rig = load_simulation_camera_rig(
            ROOT / "config/simulation/maniskill_underbody_rig.json"
        )
        self.assertEqual(rig.mount_type, "underside")
        self.assertEqual(len(rig.cameras), 1)
        self.assertEqual(rig.cameras[0].camera_id, "fisheye_down")
        self.assertEqual(rig.cameras[0].nominal_fov_deg, 200.0)
        self.assertTrue(
            all(camera.translation_in_base_m[2] < 0.0 for camera in rig.cameras)
        )
        self.assertTrue(
            all(camera.boresight_in_base_unit[2] < 0.0 for camera in rig.cameras)
        )

    def test_upward_camera_is_rejected(self) -> None:
        source = json.loads(
            (ROOT / "config/simulation/maniskill_underbody_rig.json").read_text()
        )
        source["cameras"][0]["boresight_in_base_unit"] = [0.0, 0.0, 1.0]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "invalid.json"
            path.write_text(json.dumps(source), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sit below and point below"):
                load_simulation_camera_rig(path)


if __name__ == "__main__":
    unittest.main()
