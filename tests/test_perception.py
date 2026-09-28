import math
import unittest

from omni_safety.models import ActionScores
from omni_safety.perception import (
    BoundingBox,
    Keypoint3D,
    MeiCamera,
    ObjectDetection,
    PersonDetection,
    Point2D,
    Point3D,
    TemporalActionAccumulator,
    alignment_probability,
    associate_human_objects,
    bearing_from_uav,
    estimate_aim_direction,
)


class PerceptionTests(unittest.TestCase):
    def test_object_is_linked_to_nearest_wrist_owner(self) -> None:
        people = [
            PersonDetection(
                "p1", BoundingBox(0, 0, 100, 200), 0.9, right_wrist=Point2D(80, 100)
            ),
            PersonDetection(
                "p2", BoundingBox(150, 0, 250, 200), 0.9, left_wrist=Point2D(170, 100)
            ),
        ]
        objects = [ObjectDetection("o1", BoundingBox(78, 98, 88, 108), 0.9, "prop")]
        associations = associate_human_objects(people, objects)
        self.assertEqual(len(associations), 1)
        self.assertEqual(associations[0].track_id, "p1")

    def test_far_object_is_not_associated(self) -> None:
        person = PersonDetection(
            "p1", BoundingBox(0, 0, 100, 200), 0.9, right_wrist=Point2D(80, 100)
        )
        item = ObjectDetection("o1", BoundingBox(400, 400, 420, 420), 0.9, "phone")
        self.assertEqual(associate_human_objects([person], [item]), ())

    def test_temporal_accumulator_smooths_then_resets_on_gap(self) -> None:
        accumulator = TemporalActionAccumulator(window_ms=1_200, reset_gap_ms=500)
        neutral = ActionScores(0.9, 0.05, 0.02, 0.01, 0.02)
        aiming = ActionScores(0.01, 0.01, 0.03, 0.94, 0.01)
        accumulator.update("p1", 0, neutral)
        smoothed = accumulator.update("p1", 100_000_000, aiming)
        self.assertGreater(smoothed.neutral, 0.0)
        self.assertLess(smoothed.aiming_like, aiming.aiming_like)
        reset = accumulator.update("p1", 700_000_000, aiming)
        self.assertAlmostEqual(reset.aiming_like, aiming.aiming_like)

    def test_arm_geometry_and_uav_alignment(self) -> None:
        point = lambda x, y, z: Keypoint3D(Point3D(x, y, z), 0.9)
        direction, coherence = estimate_aim_direction(
            {
                "right_shoulder": point(0, 0, 1.5),
                "right_elbow": point(0.5, 0, 1.5),
                "right_wrist": point(1.0, 0, 1.5),
            }
        )
        self.assertGreater(direction.x, 0.99)
        self.assertGreater(coherence, 0.99)
        self.assertEqual(alignment_probability(direction, Point3D(5, 0, 0)), 1.0)
        self.assertEqual(alignment_probability(direction, Point3D(-5, 0, 0)), 0.0)

    def test_mei_camera_center_unprojects_to_optical_axis(self) -> None:
        camera = MeiCamera(2.0, 1000.0, 1000.0, 640.0, 360.0)
        ray = camera.unproject(Point2D(640.0, 360.0))
        self.assertAlmostEqual(ray.x, 0.0)
        self.assertAlmostEqual(ray.y, 0.0)
        self.assertAlmostEqual(ray.z, 1.0)

    def test_bearing_is_reported_from_uav_to_person(self) -> None:
        azimuth, elevation = bearing_from_uav(Point3D(0, 0, 0), Point3D(0, 2, 2))
        self.assertAlmostEqual(azimuth, math.pi / 2)
        self.assertAlmostEqual(elevation, math.pi / 4)


if __name__ == "__main__":
    unittest.main()

