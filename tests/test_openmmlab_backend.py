import json
import hashlib
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from omni_safety.capture_protocol import (
    CaptureEnvelope,
    CompressedCameraFrame,
    UavPose,
)
from omni_safety.models import ActionScores
from omni_safety.openmmlab_backend import (
    CameraVisionResult,
    OpenMMLabBackend,
    VisionTrack2D,
    _trusted_mmengine_checkpoint_loading,
)
from omni_safety.perception import BoundingBox, ObjectDetection, Point2D
from omni_safety.perception_runtime_config import load_perception_runtime_config


ROOT = Path(__file__).resolve().parents[1]


class FakeVision:
    def infer_2d(self, _capture):
        points = {
            "right_shoulder": (Point2D(1, 1), 0.9),
            "right_elbow": (Point2D(2, 1), 0.9),
            "right_wrist": (Point2D(3, 1), 0.9),
            "left_hip": (Point2D(1, 2), 0.9),
            "right_hip": (Point2D(2, 2), 0.9),
        }
        return (
            CameraVisionResult(
                "cam0",
                5,
                5,
                [5000] * 25,
                0.001,
                (
                    VisionTrack2D(
                        "cam0",
                        "7",
                        BoundingBox(0, 0, 4, 4),
                        0.9,
                        points,
                        ActionScores(0.01, 0.01, 0.02, 0.95, 0.01),
                        0.1,
                        (1.0, 0.0),
                    ),
                ),
                (
                    ObjectDetection(
                        "cam0:o1", BoundingBox(2.5, 0.5, 3.5, 1.5), 0.9, "gun", "cam0"
                    ),
                ),
            ),
        )


class MissingDepthVision(FakeVision):
    def infer_2d(self, capture):
        result = super().infer_2d(capture)[0]
        return (replace(result, depth_values=None, meters_per_depth_unit=None),)


class MismatchedCameraVision(FakeVision):
    def infer_2d(self, capture):
        result = super().infer_2d(capture)[0]
        track = replace(result.tracks[0], camera_id="cam1")
        return (replace(result, tracks=(track,)),)


class MissingCameraVision(FakeVision):
    def infer_2d(self, _capture):
        return ()


class OpenMMLabBackendTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        calibration_directory = Path(self.temp.name)
        raw = {
            "schema_version": 1,
            "calibration_id": "rig-v1",
            "cameras": {
                "cam0": {
                    "model": "mei",
                    "intrinsics": {"xi": 1, "fx": 100, "fy": 100, "cx": 2, "cy": 2},
                    "rotation_camera_to_base": [1, 0, 0, 0, 1, 0, 0, 0, 1],
                    "translation_camera_in_base_m": [0, 0, 0]
                }
            }
        }
        (calibration_directory / "rig-v1.json").write_text(
            json.dumps(raw), encoding="utf-8"
        )
        config = load_perception_runtime_config(
            "config/perception.json", project_root=ROOT
        )
        self.config = replace(config, calibration_directory=calibration_directory)
        self.capture = CaptureEnvelope(
            "capture-1",
            1,
            1_000_000_000,
            "rig-v1",
            UavPose((0, 0, 0), (0, 0, 0, 1)),
            90,
            (CompressedCameraFrame("cam0", 5, 5, "jpeg", 0, b"rgb"),),
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_framework_independent_composition_produces_metric_observation(self) -> None:
        observations = OpenMMLabBackend(self.config, FakeVision()).infer(self.capture)
        self.assertEqual(len(observations), 1)
        self.assertTrue(observations[0].track_id.startswith("global-"))
        self.assertAlmostEqual(observations[0].distance_m, 5.0, places=2)
        self.assertGreater(observations[0].object_association_probability, 0.35)

    def test_missing_depth_is_not_misreported_as_empty_safe_scene(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "metric depth is required"):
            OpenMMLabBackend(self.config, MissingDepthVision()).infer(self.capture)

    def test_track_cannot_cross_camera_container_boundary(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "track camera"):
            OpenMMLabBackend(self.config, MismatchedCameraVision()).infer(self.capture)

    def test_missing_camera_result_is_not_treated_as_empty_scene(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "every captured camera"):
            OpenMMLabBackend(self.config, MissingCameraVision()).infer(self.capture)

    def test_trusted_checkpoint_override_is_scoped_and_integrity_checked(self) -> None:
        checkpoint = Path(self.temp.name) / "model.pth"
        checkpoint.write_bytes(b"project-owned-checkpoint")
        checkpoint.with_suffix(".pth.json").write_text(
            json.dumps(
                {
                    "size_bytes": checkpoint.stat().st_size,
                    "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                }
            ),
            encoding="utf-8",
        )
        variable = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
        previous = os.environ.get(variable)
        os.environ[variable] = "0"
        try:
            with _trusted_mmengine_checkpoint_loading((checkpoint,)):
                self.assertEqual(os.environ[variable], "1")
            self.assertEqual(os.environ[variable], "0")
            checkpoint.write_bytes(b"tampered")
            with self.assertRaisesRegex(RuntimeError, "integrity verification failed"):
                with _trusted_mmengine_checkpoint_loading((checkpoint,)):
                    pass
        finally:
            if previous is None:
                os.environ.pop(variable, None)
            else:
                os.environ[variable] = previous


if __name__ == "__main__":
    unittest.main()
