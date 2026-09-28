import unittest

from omni_safety.fisheye_synthesis import (
    equidistant_to_perspective_point,
    perspective_to_equidistant_point,
    rotate_bbox_xywh,
    rotate_point_about_image_center,
    transform_bbox_xywh,
)


class FisheyeSynthesisTests(unittest.TestCase):
    def test_center_is_fixed_and_mapping_is_invertible(self) -> None:
        width, height = 640, 480
        center = ((width - 1) / 2, (height - 1) / 2)
        self.assertEqual(
            perspective_to_equidistant_point(
                *center, width=width, height=height, half_fov_degrees=75
            ),
            center,
        )
        warped = perspective_to_equidistant_point(
            500, 300, width=width, height=height, half_fov_degrees=75
        )
        recovered = equidistant_to_perspective_point(
            *warped, width=width, height=height, half_fov_degrees=75
        )
        self.assertAlmostEqual(recovered[0], 500, places=6)
        self.assertAlmostEqual(recovered[1], 300, places=6)

    def test_bbox_is_finite_clipped_and_positive(self) -> None:
        bbox = transform_bbox_xywh(
            (500, 300, 200, 200),
            width=640,
            height=480,
            half_fov_degrees=75,
        )
        self.assertIsNotNone(bbox)
        x, y, width, height = bbox
        self.assertGreaterEqual(x, 0)
        self.assertGreaterEqual(y, 0)
        self.assertGreater(width, 0)
        self.assertGreater(height, 0)
        self.assertLessEqual(x + width, 640)
        self.assertLessEqual(y + height, 480)

    def test_invalid_angle_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            perspective_to_equidistant_point(
                1, 1, width=10, height=10, half_fov_degrees=90
            )

    def test_optical_axis_rotation_covers_azimuth_without_moving_center(self) -> None:
        width = height = 101
        center = (50.0, 50.0)
        self.assertEqual(
            rotate_point_about_image_center(
                *center, width=width, height=height, angle_degrees=137.0
            ),
            center,
        )
        rotated = rotate_point_about_image_center(
            70.0, 50.0, width=width, height=height, angle_degrees=90.0
        )
        self.assertAlmostEqual(rotated[0], 50.0, places=6)
        self.assertAlmostEqual(rotated[1], 30.0, places=6)

    def test_rotated_bbox_remains_clipped_and_positive(self) -> None:
        bbox = rotate_bbox_xywh(
            (70.0, 40.0, 20.0, 10.0),
            width=101,
            height=101,
            angle_degrees=45.0,
        )
        self.assertIsNotNone(bbox)
        x, y, box_width, box_height = bbox
        self.assertGreaterEqual(x, 0.0)
        self.assertGreaterEqual(y, 0.0)
        self.assertGreater(box_width, 0.0)
        self.assertGreater(box_height, 0.0)
        self.assertLessEqual(x + box_width, 101.0)
        self.assertLessEqual(y + box_height, 101.0)


if __name__ == "__main__":
    unittest.main()
