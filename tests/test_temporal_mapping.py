import unittest

from omni_safety.calibration import CameraCalibration
from omni_safety.capture_protocol import UavPose
from omni_safety.perception import MeiCamera, Point2D, Point3D
from omni_safety.temporal_mapping import (
    CameraRay,
    RollingOccupancyMap,
    TemporalRangeObservation,
    TimedPose,
    camera_ray_in_map,
    interpolate_pose,
    triangulate_temporal_rays,
)


class TemporalMappingTests(unittest.TestCase):
    def triangulate(self, first_origin, second_origin, surface):
        return triangulate_temporal_rays(
            CameraRay(first_origin, (surface - first_origin).normalized()),
            CameraRay(second_origin, (surface - second_origin).normalized()),
            minimum_baseline_m=0.08,
            minimum_parallax_deg=1.0,
            maximum_ray_gap_m=0.20,
            minimum_range_m=0.40,
            maximum_range_m=15.0,
        )

    def test_metric_pose_pair_triangulates_surface(self) -> None:
        surface = Point3D(0.0, 0.0, 5.0)
        result = self.triangulate(
            Point3D(0.0, 0.0, 0.0),
            Point3D(1.0, 0.0, 0.0),
            surface,
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertAlmostEqual(result.surface_point_map.x, surface.x, places=6)
        self.assertAlmostEqual(result.surface_point_map.z, surface.z, places=6)
        self.assertGreater(result.parallax_deg, 1.0)
        self.assertLess(result.ray_gap_m, 1e-6)

    def test_insufficient_baseline_does_not_invent_depth(self) -> None:
        result = self.triangulate(
            Point3D(0.0, 0.0, 0.0),
            Point3D(0.01, 0.0, 0.0),
            Point3D(0.0, 0.0, 5.0),
        )
        self.assertIsNone(result)

    def test_raw_fisheye_center_becomes_map_ray(self) -> None:
        camera = CameraCalibration(
            camera_id="fisheye_down",
            model=MeiCamera(xi=1.0, fx=100.0, fy=100.0, cx=50.0, cy=50.0),
            rotation_camera_to_base=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            translation_camera_in_base_m=Point3D(0.0, 0.0, -0.1),
        )
        ray = camera_ray_in_map(
            Point2D(50.0, 50.0),
            camera,
            UavPose((1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0)),
        )
        self.assertEqual(ray.origin_map, Point3D(1.0, 2.0, 2.9))
        self.assertEqual(ray.direction_map, Point3D(0.0, 0.0, 1.0))

    def test_capture_time_pose_is_interpolated(self) -> None:
        pose = interpolate_pose(
            TimedPose(1_000, UavPose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))),
            TimedPose(2_000, UavPose((2.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))),
            1_500,
            maximum_bracket_ns=2_000,
        )
        self.assertEqual(pose.position_enu, (1.0, 0.0, 0.0))
        self.assertEqual(pose.orientation_xyzw, (0.0, 0.0, 0.0, 1.0))

    def test_rolling_map_labels_free_occupied_and_expires_free_first(self) -> None:
        occupancy = RollingOccupancyMap(
            voxel_size_m=0.5,
            radius_m=10.0,
            free_timeout_ms=100.0,
            occupied_timeout_ms=1000.0,
            maximum_voxels=1000,
        )
        observation = TemporalRangeObservation(
            sensor_origin_map=Point3D(0.0, 0.0, 0.0),
            surface_point_map=Point3D(3.0, 0.0, 0.0),
            range_m=3.0,
            parallax_deg=5.0,
            ray_gap_m=0.01,
        )
        self.assertEqual(
            occupancy.integrate(
                (observation,), now_ns=1_000_000_000, map_center=Point3D(0, 0, 0)
            ),
            1,
        )
        fresh = occupancy.snapshot(now_ns=1_050_000_000)
        self.assertTrue(any(sample.occupancy == 0.0 for sample in fresh))
        self.assertTrue(any(sample.occupancy == 1.0 for sample in fresh))
        stale_free = occupancy.snapshot(now_ns=1_200_000_000)
        self.assertFalse(any(sample.occupancy == 0.0 for sample in stale_free))
        self.assertTrue(any(sample.occupancy == 1.0 for sample in stale_free))

    def test_rolling_map_rejects_reordered_update(self) -> None:
        occupancy = RollingOccupancyMap(
            voxel_size_m=0.5,
            radius_m=10.0,
            free_timeout_ms=100.0,
            occupied_timeout_ms=1000.0,
            maximum_voxels=1000,
        )
        occupancy.integrate((), now_ns=20, map_center=Point3D(0, 0, 0))
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            occupancy.integrate((), now_ns=19, map_center=Point3D(0, 0, 0))


if __name__ == "__main__":
    unittest.main()
