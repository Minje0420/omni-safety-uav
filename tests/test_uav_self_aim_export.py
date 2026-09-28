"""Underbody camera labels must retain actual capture and calibration provenance."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_uav_self_aim_annotations as exporter
import build_camera_target_manifest as builder
import validate_camera_aim_manifest as manifest_validator
from omni_safety.collection import create_collection_session
from validate_camera_aim_manifest import LABELS, TARGETS, validate_rows


def fixture_session(root: Path) -> Path:
    calibration_dir = root / "config/calibration"
    calibration_dir.mkdir(parents=True)
    calibration = {
        "schema_version": 1, "calibration_id": "rig-v1",
        "cameras": {"down": {"model": "mei",
                             "intrinsics": {"xi": 1.0, "fx": 100, "fy": 100, "cx": 50, "cy": 50},
                             "rotation_camera_to_base": [1, 0, 0, 0, -1, 0, 0, 0, -1],
                             "translation_camera_in_base_m": [0, 0, -0.14]}},
    }
    (calibration_dir / "rig-v1.json").write_text(json.dumps(calibration))
    path = create_collection_session(
        root, session_id="session-a", recorded_utc="2026-09-23T00:00:00Z",
        calibration_id="rig-v1", cameras=("down",), participants={"actor-a": "consent-a"},
        safety_officer="officer", manual_override_operator="pilot",
    )
    media = path.parent / "media/clip-a.mp4"
    media.write_bytes(b"video-fixture-for-provenance-validation")
    annotation = path.parent / "annotations/clip-a.json"
    annotation.write_text(json.dumps({
        "schema_version": 1, "clip_id": "clip-a", "duration_ms": 2000,
        "reviewer_id": "reviewer-b",
        "action_segments": [
            {"start_ms": 0, "end_ms": 1000, "label": "carrying", "uav_directed": False,
             "object_type": "rifle_replica"},
            {"start_ms": 1000, "end_ms": 2000, "label": "aiming_like",
             "uav_directed": True, "target_marker_id": "camera-center-marker",
             "object_type": "rifle_replica"},
        ],
    }))
    raw = json.loads(path.read_text())
    raw["clips"] = [{
        "clip_id": "clip-a", "split": "train", "scene_id": "room-a",
        "subject_ids": ["actor-a"], "media_path": "media/clip-a.mp4",
        "annotation_path": "annotations/clip-a.json", "size_bytes": media.stat().st_size,
        "sha256": hashlib.sha256(media.read_bytes()).hexdigest(),
        "conditions": {"distance_band": "near", "azimuth_deg": "0", "elevation_deg": "0",
                       "fisheye_radius_band": "center", "lighting": "bright", "occlusion": "none"},
    }]
    path.write_text(json.dumps(raw))
    return path


class UavSelfAimExportTests(unittest.TestCase):
    def test_reviewed_segment_exports_with_underbody_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            session = fixture_session(root)
            output = root / "data/annotations/uav_self_aim/clips.json"
            with patch.object(exporter, "ROOT", root):
                report = exporter.export_sessions([session], output)
            self.assertEqual(report["events"], 2)
            clips = json.loads(output.read_text())["clips"]
            self.assertEqual([clip["label"] for clip in clips], ["firearm_carrying", "aim_at_camera"])
            self.assertTrue(all(clip["viewpoint_type"] == "underbody_fisheye" for clip in clips))
            self.assertEqual(clips[1]["target_marker_id"], "camera-center-marker")
            self.assertEqual(clips[1]["object_type"], "rifle_replica")
            self.assertEqual(clips[1]["capture_mode"], "ground_static")

    def test_camera_aim_without_capture_marker_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            session = fixture_session(root)
            annotation = session.parent / "annotations/clip-a.json"
            raw = json.loads(annotation.read_text())
            del raw["action_segments"][1]["target_marker_id"]
            annotation.write_text(json.dumps(raw))
            with patch.object(exporter, "ROOT", root):
                with self.assertRaisesRegex(ValueError, "target_marker_id"):
                    exporter.export_sessions([session], root / "data/annotations/uav_self_aim/clips.json")

    def test_camera_aim_without_reviewed_object_type_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            session = fixture_session(root)
            annotation = session.parent / "annotations/clip-a.json"
            raw = json.loads(annotation.read_text())
            del raw["action_segments"][1]["object_type"]
            annotation.write_text(json.dumps(raw))
            with patch.object(exporter, "ROOT", root):
                with self.assertRaisesRegex(ValueError, "object_type"):
                    exporter.export_sessions([session], root / "data/annotations/uav_self_aim/clips.json")

    def test_underbody_manifest_requires_provenance_and_keeps_viewpoint(self):
        rows = []
        for split in ("train", "validation", "test"):
            for label in LABELS:
                rows.append({
                    "path": f"data/processed/uav_self_aim/{split}-{label}.jpg",
                    "sha256": f"frame-{split}-{label}", "split": split, "label": label,
                    "observed_target": TARGETS[label], "clip_id": f"clip-{split}-{label}",
                    "subject_id": f"actor-{split}", "session_id": f"session-{split}",
                    "scene_id": f"scene-{split}",
                    "camera_setup_id": "rig-v1", "camera_id": "down", "reviewer_id": "reviewer",
                    "source_video_path": f"data/raw/own_fisheye/session-{split}/media/{label}.mp4",
                    "source_video_sha256": f"video-{split}-{label}",
                    "viewpoint_type": "underbody_fisheye", "calibration_id": "rig-v1",
                    "calibration_sha256": "calibration-hash",
                    "collection_session_path": f"data/raw/own_fisheye/session-{split}/session.json",
                    "collection_session_sha256": f"session-hash-{split}",
                    "capture_mode": "flight" if split == "test" else "ground_static",
                    "target_marker_id": "camera-center-marker" if label == "aim_at_camera" else None,
                    "object_type": "rifle_replica" if label != "ordinary" else None,
                })
        audit = validate_rows(rows, verify_images=False)
        self.assertEqual(audit["viewpoint_type"], "underbody_fisheye")
        self.assertEqual(audit["capture_modes_by_split"]["test"], ["flight"])
        self.assertEqual(audit["independent_events_by_object_type"]["test"]["rifle_replica"], 3)
        self.assertEqual(audit["independent_events_by_object_type_and_label"]["test"]
                         ["rifle_replica"], {
            "aim_at_camera": 1, "aim_elsewhere": 1, "firearm_carrying": 1,
        })
        rows[-1]["target_marker_id"] = None
        with self.assertRaisesRegex(ValueError, "target_marker_id"):
            validate_rows(rows, verify_images=False)
        rows[-1]["target_marker_id"] = "camera-center-marker"
        rows[-1]["scene_id"] = "scene-train"
        with self.assertRaisesRegex(ValueError, "scene leakage"):
            validate_rows(rows, verify_images=False)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg tools unavailable")
    def test_underbody_export_to_frame_manifest_software_path(self):
        """Temporary color clips test software plumbing, never classifier accuracy."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            calibration_dir = root / "config/calibration"
            calibration_dir.mkdir(parents=True)
            (calibration_dir / "rig-v1.json").write_text(json.dumps({
                "schema_version": 1, "calibration_id": "rig-v1",
                "cameras": {"down": {"model": "mei",
                                     "intrinsics": {"xi": 1, "fx": 100, "fy": 100, "cx": 48, "cy": 48},
                                     "rotation_camera_to_base": [1, 0, 0, 0, -1, 0, 0, 0, -1],
                                     "translation_camera_in_base_m": [0, 0, -0.14]}},
            }))
            sessions = []
            for split, color, box_x in (("train", "red", 0), ("validation", "green", 20),
                                        ("test", "blue", 40)):
                session = create_collection_session(
                    root, session_id=f"session-{split}", recorded_utc="2026-09-23T00:00:00Z",
                    calibration_id="rig-v1", cameras=("down",),
                    participants={f"actor-{split}": f"consent-{split}"},
                    safety_officer="officer", manual_override_operator="pilot",
                    capture_mode="flight" if split == "test" else "ground_static",
                )
                video = session.parent / "media/clip.mp4"
                subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                                "-f", "lavfi", "-i", "testsrc=s=96x96:r=4:d=4",
                                "-vf", f"drawbox=x={box_x}:y=0:w=12:h=12:color={color}:t=fill",
                                "-c:v", "mpeg4", str(video)], check=True)
                annotation = session.parent / "annotations/clip.json"
                annotation.write_text(json.dumps({
                    "schema_version": 1, "clip_id": "clip", "duration_ms": 4000,
                    "reviewer_id": f"reviewer-{split}",
                    "action_segments": [
                        {"start_ms": 0, "end_ms": 1000, "label": "neutral", "uav_directed": False},
                        {"start_ms": 1000, "end_ms": 2000, "label": "carrying", "uav_directed": False,
                         "object_type": "rifle_replica"},
                        {"start_ms": 2000, "end_ms": 3000, "label": "aiming_like", "uav_directed": False,
                         "object_type": "rifle_replica"},
                        {"start_ms": 3000, "end_ms": 4000, "label": "aiming_like", "uav_directed": True,
                         "target_marker_id": "camera-center-marker", "object_type": "rifle_replica"},
                    ],
                }))
                raw = json.loads(session.read_text())
                if split == "test":
                    raw["safety"]["geofence_verified"] = True
                    raw["safety"]["manual_override_verified"] = True
                raw["clips"] = [{
                    "clip_id": "clip", "split": split, "scene_id": f"scene-{split}",
                    "subject_ids": [f"actor-{split}"], "media_path": "media/clip.mp4",
                    "annotation_path": "annotations/clip.json", "size_bytes": video.stat().st_size,
                    "sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
                    "conditions": {"distance_band": "near", "azimuth_deg": "0",
                                   "elevation_deg": "0", "fisheye_radius_band": "center",
                                   "lighting": "bright", "occlusion": "none"},
                }]
                session.write_text(json.dumps(raw))
                sessions.append(session)
            annotations = root / "data/annotations/uav_self_aim/clips.json"
            frames = root / "data/processed/uav_self_aim_v1"
            manifest = root / "data/annotations/uav_self_aim/manifest.json"
            with patch.object(exporter, "ROOT", root), patch.object(builder, "ROOT", root), patch.object(
                    manifest_validator, "ROOT", root):
                self.assertEqual(exporter.export_sessions(sessions, annotations)["events"], 12)
                report = builder.build(annotations, frames, manifest, 2.0)
                self.assertEqual(report["audit"]["viewpoint_type"], "underbody_fisheye")
                self.assertEqual(report["audit"]["capture_modes_by_split"]["test"], ["flight"])
                self.assertGreaterEqual(report["frames"], 12)


if __name__ == "__main__":
    unittest.main()
