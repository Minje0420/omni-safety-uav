import unittest

from omni_safety.models import ActionScores
from omni_safety.perception import (
    BoundingBox,
    Keypoint3D,
    ObjectDetection,
    PersonDetection,
    Point2D,
    Point3D,
)
from omni_safety.perception_pipeline import PerceptionAssembler, TrackModelOutput
from omni_safety.tracking import CameraTracklet, CrossCameraTrackManager


class TrackingPipelineTests(unittest.TestCase):
    def test_adjacent_camera_tracklets_keep_one_global_id(self) -> None:
        manager = CrossCameraTrackManager()
        first = manager.update(
            [CameraTracklet("cam0", "1", 0, Point3D(1, 0, 0), (1.0, 0.0), 0.9)]
        )[0]
        second = manager.update(
            [
                CameraTracklet(
                    "cam1", "8", 100_000_000, Point3D(0.99, 0.05, 0), (0.99, 0.01), 0.9
                )
            ]
        )[0]
        self.assertEqual(first.global_track_id, second.global_track_id)

    def test_different_appearance_does_not_cross_camera_merge(self) -> None:
        manager = CrossCameraTrackManager(minimum_appearance_similarity=0.8)
        first = manager.update(
            [CameraTracklet("cam0", "1", 0, Point3D(1, 0, 0), (1.0, 0.0), 0.9)]
        )[0]
        second = manager.update(
            [CameraTracklet("cam1", "8", 10, Point3D(1, 0, 0), (0.0, 1.0), 0.9)]
        )[0]
        self.assertNotEqual(first.global_track_id, second.global_track_id)

    def test_same_person_in_two_synchronized_cameras_gets_one_global_id(self) -> None:
        manager = CrossCameraTrackManager()
        assignments = manager.update(
            [
                CameraTracklet("cam0", "1", 10, Point3D(1, 0, 0), (1.0, 0.0), 0.95),
                CameraTracklet("cam1", "8", 10, Point3D(0.99, 0.02, 0), (0.99, 0.01), 0.90),
            ]
        )
        self.assertEqual(assignments[0].global_track_id, assignments[1].global_track_id)

    def test_two_people_in_one_camera_never_share_a_global_id(self) -> None:
        manager = CrossCameraTrackManager()
        assignments = manager.update(
            [
                CameraTracklet("cam0", "1", 10, Point3D(1, 0, 0), (1.0, 0.0), 0.95),
                CameraTracklet("cam0", "2", 10, Point3D(0.99, 0.02, 0), (0.99, 0.01), 0.90),
            ]
        )
        self.assertNotEqual(assignments[0].global_track_id, assignments[1].global_track_id)

    def test_pipeline_combines_existing_model_outputs(self) -> None:
        keypoint = lambda x: Keypoint3D(Point3D(x, 0, 1.5), 0.95)
        person = PersonDetection(
            "global-1",
            BoundingBox(0, 0, 100, 200),
            0.95,
            right_wrist=Point2D(80, 100),
        )
        track = TrackModelOutput(
            person=person,
            keypoints_3d={
                "right_shoulder": keypoint(0),
                "right_elbow": keypoint(0.5),
                "right_wrist": keypoint(1.0),
            },
            person_position_map=Point3D(0, 0, 0),
            instantaneous_actions=ActionScores(0.01, 0.01, 0.02, 0.95, 0.01),
            backend_uncertainty=0.05,
        )
        item = ObjectDetection("object-1", BoundingBox(78, 98, 88, 108), 0.95, "prop")
        observations = PerceptionAssembler().assemble(
            capture_id="frame-1",
            sequence=1,
            capture_monotonic_ns=1_000_000_000,
            received_monotonic_ns=1_100_000_000,
            tracks=[track],
            objects=[item],
            uav_position_map=Point3D(5, 0, 0),
        )
        self.assertEqual(len(observations), 1)
        self.assertGreater(observations[0].uav_alignment_probability, 0.9)
        self.assertGreater(observations[0].object_association_probability, 0.7)
        self.assertEqual(observations[0].attributes["association_label"], "prop")


if __name__ == "__main__":
    unittest.main()
