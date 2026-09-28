import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from omni_safety.collection import (
    create_collection_session,
    register_collection_clip,
    validate_collection_session,
)


class CollectionTests(unittest.TestCase):
    @staticmethod
    def write_calibration(root: Path, cameras=("cam0", "cam1"), *, downward=False) -> None:
        directory = root / "config/calibration"
        directory.mkdir(parents=True)
        camera = {
            "model": "mei",
            "intrinsics": {"xi": 1, "fx": 100, "fy": 100, "cx": 50, "cy": 50},
            "rotation_camera_to_base": [1, 0, 0, 0, -1 if downward else 1, 0,
                                        0, 0, -1 if downward else 1],
            "translation_camera_in_base_m": [0, 0, -0.14 if downward else 0],
        }
        (directory / "rig-v1.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "calibration_id": "rig-v1",
                    "cameras": {name: camera for name in cameras},
                }
            )
        )

    def test_session_is_project_contained_and_requires_flight_checks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_calibration(root)
            path = create_collection_session(
                root,
                session_id="pilot-001",
                recorded_utc="2026-09-14T02:00:00Z",
                calibration_id="rig-v1",
                cameras=("cam0", "cam1"),
                participants={"p01": "consent-01"},
                safety_officer="officer",
                manual_override_operator="pilot",
            )
            self.assertTrue(path.is_relative_to(root / "data"))
            errors = validate_collection_session(path, root)
            self.assertIn("geofence must be verified before flight collection", errors)
            self.assertIn("manual override must be verified before flight collection", errors)
            self.assertEqual(
                validate_collection_session(path, root, require_flight_safety=False), ()
            )

    def test_leakage_and_missing_consent_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_calibration(root, ("cam0",))
            path = create_collection_session(
                root,
                session_id="pilot-002",
                recorded_utc="2026-09-14T02:00:00Z",
                calibration_id="rig-v1",
                cameras=("cam0",),
                participants={"p01": "consent-01"},
                safety_officer="officer",
                manual_override_operator="pilot",
            )
            raw = json.loads(path.read_text())
            common = {
                "media_path": "media/missing.mp4",
                "annotation_path": "annotations/missing.json",
                "scene_id": "scene-1",
                "conditions": {
                    "distance_band": "near",
                    "azimuth_deg": "0",
                    "elevation_deg": "0",
                    "fisheye_radius_band": "center",
                    "lighting": "day",
                    "occlusion": "none"
                },
                "sha256": "0" * 64,
                "size_bytes": 1
            }
            raw["clips"] = [
                {**common, "clip_id": "a", "split": "train", "subject_ids": ["p01"]},
                {**common, "clip_id": "b", "split": "test", "subject_ids": ["p01", "p02"]},
            ]
            path.write_text(json.dumps(raw))
            errors = validate_collection_session(
                path, root, require_files=False, require_flight_safety=False
            )
            self.assertTrue(any("subject leakage" in error for error in errors))
            self.assertIn("missing valid consent for subject p02", errors)
            self.assertTrue(any("scene leakage" in error for error in errors))

    def test_session_creation_never_overwrites(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            arguments = dict(
                session_id="pilot-003",
                recorded_utc="2026-09-14T02:00:00Z",
                calibration_id="rig-v1",
                cameras=("cam0",),
                participants={"p01": "consent-01"},
                safety_officer="officer",
                manual_override_operator="pilot",
            )
            create_collection_session(temporary, **arguments)
            with self.assertRaises(FileExistsError):
                create_collection_session(temporary, **arguments)

    def test_declared_flight_cannot_bypass_flight_safety_check(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_calibration(root, ("cam0",))
            path = create_collection_session(
                root, session_id="flight-001", recorded_utc="2026-09-23T00:00:00Z",
                calibration_id="rig-v1", cameras=("cam0",),
                participants={"p01": "consent-01"}, safety_officer="officer",
                manual_override_operator="pilot", capture_mode="flight",
            )
            errors = validate_collection_session(path, root, require_flight_safety=False)
            self.assertIn("geofence must be verified before flight collection", errors)
            self.assertIn("manual override must be verified before flight collection", errors)

    def test_register_video_creates_unknown_review_template_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_calibration(root, ("down",), downward=True)
            session = create_collection_session(
                root, session_id="pilot-004", recorded_utc="2026-09-23T00:00:00Z",
                calibration_id="rig-v1", cameras=("down",),
                participants={"actor-a": "consent-a"}, safety_officer="officer",
                manual_override_operator="pilot",
            )
            (session.parent / "media/clip-a.mp4").write_bytes(b"fixture-video")
            kwargs = dict(clip_id="clip-a", media_name="clip-a.mp4", split="train",
                          scene_id="room-a", subject_id="actor-a", distance_band="near",
                          azimuth_deg=45.0, elevation_deg=0.0,
                          fisheye_radius_band="edge", lighting="bright", occlusion="none")
            probe = subprocess.CompletedProcess(
                [], 0, stdout=json.dumps({
                    "streams": [{"codec_type": "video"}], "format": {"duration": "2.0"},
                }), stderr="",
            )
            with patch("omni_safety.collection.subprocess.run", return_value=probe):
                annotation = register_collection_clip(root, session, **kwargs)
                with self.assertRaises(FileExistsError):
                    register_collection_clip(root, session, **kwargs)
            reviewed = json.loads(annotation.read_text())
            self.assertNotIn("reviewer_id", reviewed)
            self.assertEqual(reviewed["action_segments"], [
                {"start_ms": 0, "end_ms": 2000, "label": "unknown", "uav_directed": None},
            ])
            self.assertEqual(len(json.loads(session.read_text())["clips"]), 1)
            self.assertEqual(validate_collection_session(
                session, root, verify_hashes=True, require_flight_safety=False), ())
            (session.parent / "media/clip-b.mp4").write_bytes(b"second-fixture-video")
            with patch("omni_safety.collection.subprocess.run", return_value=probe):
                with self.assertRaisesRegex(ValueError, "subject leakage"):
                    register_collection_clip(root, session, **{
                        **kwargs, "clip_id": "clip-b", "media_name": "clip-b.mp4", "split": "test",
                    })
            self.assertFalse((session.parent / "annotations/clip-b.json").exists())
            self.assertEqual(len(json.loads(session.read_text())["clips"]), 1)
            (session.parent / "media/clip-c.mp4").write_bytes(b"fixture-video")
            with patch("omni_safety.collection.subprocess.run", return_value=probe):
                with self.assertRaisesRegex(ValueError, "same source video bytes"):
                    register_collection_clip(root, session, **{
                        **kwargs, "clip_id": "clip-c", "media_name": "clip-c.mp4",
                    })
            (session.parent / "media/clip-d.mp4").write_bytes(b"audio-only-fixture")
            audio_probe = subprocess.CompletedProcess(
                [], 0, stdout=json.dumps({"streams": [], "format": {"duration": "2.0"}}),
                stderr="",
            )
            with patch("omni_safety.collection.subprocess.run", return_value=audio_probe):
                with self.assertRaisesRegex(ValueError, "no video stream"):
                    register_collection_clip(root, session, **{
                        **kwargs, "clip_id": "clip-d", "media_name": "clip-d.mp4",
                    })
            self.assertFalse((session.parent / "annotations/clip-c.json").exists())
            self.assertFalse((session.parent / "annotations/clip-d.json").exists())

    def test_register_flight_video_requires_safety_signoff(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_calibration(root, ("down",), downward=True)
            session = create_collection_session(
                root, session_id="flight-002", recorded_utc="2026-09-23T00:00:00Z",
                calibration_id="rig-v1", cameras=("down",),
                participants={"actor-a": "consent-a"}, safety_officer="officer",
                manual_override_operator="pilot", capture_mode="flight",
            )
            (session.parent / "media/clip-a.mp4").write_bytes(b"fixture-video")
            with self.assertRaisesRegex(ValueError, "geofence"):
                register_collection_clip(
                    root, session, clip_id="clip-a", media_name="clip-a.mp4",
                    split="test", scene_id="room-a", subject_id="actor-a",
                    distance_band="near", azimuth_deg=0, elevation_deg=0,
                    fisheye_radius_band="center", lighting="bright", occlusion="none",
                )
            self.assertFalse((session.parent / "annotations/clip-a.json").exists())

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg tools unavailable")
    def test_register_actual_video_probe_and_hash(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_calibration(root, ("down",), downward=True)
            session = create_collection_session(
                root, session_id="pilot-005", recorded_utc="2026-09-23T00:00:00Z",
                calibration_id="rig-v1", cameras=("down",),
                participants={"actor-a": "consent-a"}, safety_officer="officer",
                manual_override_operator="pilot",
            )
            media = session.parent / "media/clip-a.mp4"
            subprocess.run([
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=blue:s=96x96:r=4:d=1",
                "-c:v", "mpeg4", str(media),
            ], check=True)
            annotation = register_collection_clip(
                root, session, clip_id="clip-a", media_name="clip-a.mp4",
                split="train", scene_id="room-a", subject_id="actor-a",
                distance_band="mid", azimuth_deg=0, elevation_deg=0,
                fisheye_radius_band="center", lighting="bright", occlusion="none",
            )
            self.assertTrue(annotation.is_file())
            self.assertEqual(validate_collection_session(
                session, root, verify_hashes=True, require_flight_safety=False), ())


if __name__ == "__main__":
    unittest.main()
