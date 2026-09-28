import importlib.util
import unittest

import numpy as np


OPENMMLAB_AVAILABLE = all(
    importlib.util.find_spec(name) is not None for name in ("mmcv", "mmaction")
)


@unittest.skipUnless(OPENMMLAB_AVAILABLE, "MMAction2 environment is not installed")
class MMActionFisheyeTransformTests(unittest.TestCase):
    def test_fixed_transform_is_temporally_consistent(self) -> None:
        from omni_safety.mmaction_transforms import SyntheticEquidistantFisheye

        frame = np.zeros((65, 65, 3), dtype=np.uint8)
        frame[15:25, 44:54] = (10, 120, 240)
        transform = SyntheticEquidistantFisheye(
            half_fov_degrees=76.0,
            azimuth_degrees=135.0,
            probability=1.0,
        )
        result = transform({"imgs": [frame.copy() for _ in range(8)]})

        self.assertTrue(result["fisheye_applied"])
        self.assertEqual(result["fisheye_half_fov_degrees"], 76.0)
        self.assertEqual(result["azimuth_rotation_degrees"], 135.0)
        self.assertEqual(result["azimuth_band_45deg"], 3)
        for transformed in result["imgs"][1:]:
            np.testing.assert_array_equal(transformed, result["imgs"][0])

    def test_disabled_transform_preserves_frames(self) -> None:
        from omni_safety.mmaction_transforms import SyntheticEquidistantFisheye

        frame = np.arange(27, dtype=np.uint8).reshape(3, 3, 3)
        result = SyntheticEquidistantFisheye(probability=0.0)(
            {"imgs": [frame.copy()]}
        )
        self.assertFalse(result["fisheye_applied"])
        np.testing.assert_array_equal(result["imgs"][0], frame)

    def test_inconsistent_frame_shapes_are_rejected(self) -> None:
        from omni_safety.mmaction_transforms import SyntheticEquidistantFisheye

        with self.assertRaisesRegex(ValueError, "identical dimensions"):
            SyntheticEquidistantFisheye()(
                {
                    "imgs": [
                        np.zeros((16, 16, 3), dtype=np.uint8),
                        np.zeros((15, 16, 3), dtype=np.uint8),
                    ]
                }
            )


if __name__ == "__main__":
    unittest.main()
