import json
import tempfile
import unittest
from pathlib import Path

from omni_safety.calibration import (
    CameraCalibration,
    keypoints_to_map,
    load_rig_calibration,
    pixel_depth_to_map,
    sample_radial_depth_m,
)
from omni_safety.capture_protocol import UavPose
from omni_safety.perception import MeiCamera, Point2D, Point3D


class CalibrationTests(unittest.TestCase):
    def camera(self) -> CameraCalibration:
        return CameraCalibration(
            "cam0",
            MeiCamera(1.0, 100.0, 100.0, 1.0, 1.0),
            (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            Point3D(0.0, 0.0, 0.0),
        )

    def test_center_depth_is_transformed_to_map(self) -> None:
        point = pixel_depth_to_map(
            Point2D(1.0, 1.0),
            5.0,
            self.camera(),
            UavPose((1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0)),
        )
        self.assertAlmostEqual(point.x, 1.0)
        self.assertAlmostEqual(point.y, 2.0)
        self.assertAlmostEqual(point.z, 8.0)

    def test_depth_sampler_ignores_zero_and_uses_local_median(self) -> None:
        values = [0, 1000, 0, 900, 1100, 50000, 0, 0, 0]
        depth = sample_radial_depth_m(
            values,
            width=3,
            height=3,
            pixel=Point2D(1, 1),
            meters_per_unit=0.001,
            radius=1,
        )
        self.assertAlmostEqual(depth, 1.05)

    def test_keypoint_without_depth_is_not_promoted_to_3d(self) -> None:
        result = keypoints_to_map(
            {"right_wrist": (Point2D(1, 1), 0.9)},
            [0] * 9,
            width=3,
            height=3,
            meters_per_unit=0.001,
            camera=self.camera(),
            pose=UavPose((0, 0, 0), (0, 0, 0, 1)),
            minimum_confidence=0.3,
        )
        self.assertEqual(result, {})

    def test_registry_rejects_path_like_calibration_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "invalid calibration_id"):
                load_rig_calibration(directory, "../outside")

    def test_registry_loads_identity_rig(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = {
                "schema_version": 1,
                "calibration_id": "rig-v1",
                "cameras": {
                    "cam0": {
                        "model": "mei",
                        "intrinsics": {"xi": 1, "fx": 100, "fy": 100, "cx": 1, "cy": 1},
                        "rotation_camera_to_base": [1, 0, 0, 0, 1, 0, 0, 0, 1],
                        "translation_camera_in_base_m": [0, 0, 0]
                    }
                }
            }
            (root / "rig-v1.json").write_text(json.dumps(raw), encoding="utf-8")
            rig = load_rig_calibration(root, "rig-v1")
            self.assertIn("cam0", rig.cameras)


if __name__ == "__main__":
    unittest.main()
