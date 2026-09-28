import json
import tempfile
import unittest
from pathlib import Path

from omni_safety.collection import (
    create_collection_session,
    validate_collection_session,
)


class CollectionTests(unittest.TestCase):
    @staticmethod
    def write_calibration(root: Path, cameras=("cam0", "cam1")) -> None:
        directory = root / "config/calibration"
        directory.mkdir(parents=True)
        camera = {
            "model": "mei",
            "intrinsics": {"xi": 1, "fx": 100, "fy": 100, "cx": 50, "cy": 50},
            "rotation_camera_to_base": [1, 0, 0, 0, 1, 0, 0, 0, 1],
            "translation_camera_in_base_m": [0, 0, 0],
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


if __name__ == "__main__":
    unittest.main()
