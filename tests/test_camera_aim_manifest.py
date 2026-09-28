"""Camera-target labels must not be inferred from the dataset's forward action code."""

import json
import sys
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from validate_camera_aim_manifest import LABELS, TARGETS, validate_rows
from build_camera_target_manifest import validate_clips
from predict_security_camera_target import CameraTargetPredictor, interpret_clip
import build_camera_target_manifest as builder_module
import validate_camera_aim_manifest as validator_module
from security_rgb.camera_target import (
    CLASSES as MODEL_CLASSES, choose_operating_point, clip_mean_logits, evaluate, goal_gate,
    object_type_goal_gate, subgroup_metrics, viewpoint_goal_gate,
    wilson_95_interval,
)
from security_rgb.model import checkpoint_digest


def examples():
    rows = []
    for split in ("train", "validation", "test"):
        for label in LABELS:
            rows.append({"path": "data/placeholder.jpg", "sha256": f"{split}-{label}",
                         "split": split, "label": label, "observed_target": TARGETS[label],
                         "clip_id": f"clip-{split}-{label}", "subject_id": f"subject-{split}",
                         "session_id": f"session-{split}", "camera_id": f"camera-{split}",
                         "camera_setup_id": f"setup-{split}", "reviewer_id": "independent-reviewer"})
    return rows


class CameraAimManifestTests(unittest.TestCase):
    def test_true_camera_target_manifest_has_independent_people_and_clips(self):
        audit = validate_rows(examples(), verify_images=False)
        self.assertEqual(audit["independent_clips_by_split"]["test"]["aim_at_camera"], 1)
        self.assertEqual(audit["persons_by_split"]["test"], 1)

    def test_forward_action_is_not_accepted_as_camera_target_proof(self):
        rows = examples()
        selected = next(row for row in rows if row["label"] == "aim_at_camera")
        selected["observed_target"] = "forward"
        with self.assertRaisesRegex(ValueError, "disagree"):
            validate_rows(rows, verify_images=False)

    def test_same_person_in_train_and_test_is_rejected(self):
        rows = examples()
        selected = next(row for row in rows if row["split"] == "test")
        selected["subject_id"] = "subject-train"
        with self.assertRaisesRegex(ValueError, "person leakage"):
            validate_rows(rows, verify_images=False)

    def test_same_source_video_cannot_cross_splits(self):
        rows = examples()
        rows[0]["source_video_sha256"] = "same-original-video"
        rows[0]["source_video_path"] = "data/raw/camera_target/reused.mp4"
        rows[-1]["source_video_sha256"] = "same-original-video"
        rows[-1]["source_video_path"] = "data/raw/camera_target/reused.mp4"
        with self.assertRaisesRegex(ValueError, "source video leakage"):
            validate_rows(rows, verify_images=False)

    def test_reused_image_cannot_count_as_two_events(self):
        rows = examples()
        rows[1]["sha256"] = rows[0]["sha256"]
        with self.assertRaisesRegex(ValueError, "same image appears in multiple clips"):
            validate_rows(rows, verify_images=False)

    def test_person_cannot_change_inside_one_event(self):
        rows = examples()
        rows.append(dict(rows[0], path="data/another-frame.jpg", sha256="new-image",
                         subject_id="different-person"))
        with self.assertRaisesRegex(ValueError, "clip metadata changes"):
            validate_rows(rows, verify_images=False)

    def test_clip_builder_requires_reviewed_split_complete_events(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "data/raw/camera_target"
            raw.mkdir(parents=True)
            clips = []
            for index, row in enumerate(examples()):
                video = raw / f"video_{index}.mp4"
                video.write_bytes(f"fixture-{index}".encode())
                clips.append({"video_path": str(video.relative_to(root)),
                              "clip_id": row["clip_id"], "subject_id": row["subject_id"],
                              "session_id": row["session_id"], "camera_setup_id": row["camera_setup_id"],
                              "camera_id": row["camera_id"], "reviewer_id": row["reviewer_id"],
                              "split": row["split"], "label": row["label"],
                              "observed_target": row["observed_target"],
                              "start_s": 0, "end_s": 1})
            with patch("build_camera_target_manifest.ROOT", root), patch(
                    "build_camera_target_manifest.RAW_ROOT", raw), patch(
                    "build_camera_target_manifest.probe_duration", return_value=2.0):
                self.assertEqual(len(validate_clips(clips)), 12)
                clips[-1]["video_path"] = clips[0]["video_path"]
                with self.assertRaisesRegex(ValueError, "source video leakage"):
                    validate_clips(clips)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg tools unavailable")
    def test_clip_builder_extracts_and_verifies_frames(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "data/raw/camera_target"
            raw.mkdir(parents=True)
            clips = []
            for index, row in enumerate(examples()):
                video = raw / f"video_{index}.mp4"
                color = f"0x{(index * 20) % 256:02x}{(index * 53) % 256:02x}{(index * 97) % 256:02x}"
                subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                                "-f", "lavfi", "-i", f"color=c={color}:s=96x96:r=4:d=1",
                                "-c:v", "mpeg4", str(video)], check=True)
                clips.append({"video_path": str(video.relative_to(root)),
                              "clip_id": row["clip_id"], "subject_id": row["subject_id"],
                              "session_id": row["session_id"], "camera_setup_id": row["camera_setup_id"],
                              "camera_id": row["camera_id"], "reviewer_id": row["reviewer_id"],
                              "split": row["split"], "label": row["label"],
                              "observed_target": row["observed_target"],
                              "start_s": 0, "end_s": 0.8})
            annotation_path = root / "clips.json"
            annotation_path.write_text(json.dumps({
                "schema_version": 1, "task": "camera_target_clip_annotations", "clips": clips,
            }))
            output = root / "data/processed/camera_target_v1"
            manifest = root / "data/annotations/camera_target/manifest.json"
            with patch.object(builder_module, "ROOT", root), patch.object(
                    builder_module, "RAW_ROOT", raw), patch.object(validator_module, "ROOT", root):
                result = builder_module.build(annotation_path, output, manifest, 2.0)
                self.assertEqual(result["reviewed_events"], 12)
                self.assertGreaterEqual(result["frames"], 12)
                self.assertEqual(validator_module.validate_rows(
                    json.loads(manifest.read_text())["items"])["status"], "passed")

    def test_repeated_frames_count_as_one_clip(self):
        rows = examples()
        another_frame = dict(rows[0], path="data/placeholder-2.jpg", sha256="different-hash")
        rows.append(another_frame)
        audit = validate_rows(rows, verify_images=False)
        self.assertEqual(audit["frames_by_split"]["train"]["ordinary"], 2)
        self.assertEqual(audit["independent_clips_by_split"]["train"]["ordinary"], 1)

    def test_each_negative_class_has_its_own_false_alarm_limit(self):
        scores = np.array([0.01] * 100 + [0.8, 0.9, 0.93, 0.95])
        labels = np.array([0] * 100 + [1, 2, 3, 3])
        probabilities = np.zeros((len(scores), len(MODEL_CLASSES)))
        probabilities[:, 0] = 1 - scores
        probabilities[:, 3] = scores
        gate = choose_operating_point(probabilities, labels, 0.05)
        self.assertGreater(gate["threshold"], 0.9)
        self.assertEqual(gate["validation_camera_aim_recall"], 1.0)
        self.assertEqual(gate["validation_negative_false_positive_rates"]["aim_elsewhere"], 0.0)

    def test_repeated_frames_cannot_inflate_camera_aim_recall(self):
        rows = [{"clip_id": "camera-event", "label": "aim_at_camera"}] * 12
        rows += [{"clip_id": "other-event", "label": "aim_elsewhere"}]
        logits = np.array([[0, 0, 0, 4]] * 12 + [[0, 0, 4, 0]], dtype=float)
        mean, labels, names = clip_mean_logits(logits, rows)
        self.assertEqual(len(names), 2)
        self.assertEqual(labels.tolist(), [3, 2])
        self.assertEqual(mean.shape, (2, 4))

    def test_one_correct_event_does_not_prove_95_percent_reliability(self):
        self.assertLess(wilson_95_interval(1, 1)[0], 0.95)
        scores = np.eye(4)[[0, 1, 2, 3]]
        result = evaluate(scores, np.arange(4), 0.5)
        self.assertEqual(result["camera_aim_review_by_truth"]["aim_at_camera"]["rate"], 1.0)
        self.assertLess(result["camera_aim_review_by_truth"]["aim_at_camera"]["wilson_95_interval"][0], 0.95)

    def test_98_percent_gate_requires_enough_events_and_actual_camera_class_recall(self):
        labels = np.repeat(np.arange(4), 100)
        perfect = np.eye(4)[labels].copy()
        self.assertTrue(goal_gate(evaluate(perfect, labels, 0.8))["passed"])
        tiny = goal_gate(evaluate(np.eye(4), np.arange(4), 0.8))
        self.assertFalse(tiny["passed"])
        self.assertFalse(tiny["requirements_met"]["minimum_events_each_class"])
        missed = perfect.copy()
        missed[-3:] = np.array([0, 0, 1, 0])
        missed_gate = goal_gate(evaluate(missed, labels, 0.8))
        self.assertFalse(missed_gate["passed"])
        self.assertFalse(missed_gate["requirements_met"]["camera_aim_class_recall"])

    def test_98_percent_gate_rejects_negative_false_alerts(self):
        labels = np.repeat(np.arange(4), 100)
        probabilities = np.eye(4)[labels].copy()
        probabilities[:6] = np.array([0.06, 0, 0, 0.94])
        decision = goal_gate(evaluate(probabilities, labels, 0.8))
        self.assertFalse(decision["passed"])
        self.assertFalse(decision["requirements_met"]["negative_review_false_alarm_each_class"])

    def test_underbody_98_percent_gate_rejects_ground_only_test(self):
        labels = np.repeat(np.arange(4), 100)
        perfect = evaluate(np.eye(4)[labels], labels, 0.8)
        audit = {"viewpoint_type": "underbody_fisheye",
                 "capture_modes_by_split": {"test": ["ground_static"]}}
        self.assertFalse(viewpoint_goal_gate(perfect, audit)["passed"])
        audit["capture_modes_by_split"]["test"] = ["flight"]
        self.assertTrue(viewpoint_goal_gate(perfect, audit)["passed"])

    def test_object_type_gate_does_not_hide_missing_pistol_events(self):
        clip_ids = [f"event-{index}" for index in range(12)]
        labels = np.array([1, 1, 2, 2, 3, 3] * 2)
        perfect = np.eye(4)[labels].copy()
        rows = [{"clip_id": clip_ids[index],
                 "object_type": "rifle_replica" if index < 6 else "pistol_replica"}
                for index in range(12)]
        decision = object_type_goal_gate(
            perfect, labels, clip_ids, rows, 0.8,
            ["rifle_replica", "pistol_replica"], minimum_events_per_type=2,
        )
        self.assertTrue(decision["passed"])
        self.assertFalse(object_type_goal_gate(
            perfect, labels, clip_ids, rows, 0.8, [], minimum_events_per_type=2,
        )["passed"])
        self.assertFalse(object_type_goal_gate(
            perfect, labels, clip_ids, rows, 0.8,
            ["rifle_replica", "pistol_replica", "launcher_replica"], minimum_events_per_type=2,
        )["passed"])
        missed = perfect.copy()
        missed[-1] = [0, 0, 1, 0]
        self.assertFalse(object_type_goal_gate(
            missed, labels, clip_ids, rows, 0.8,
            ["rifle_replica", "pistol_replica"], minimum_events_per_type=2,
        )["passed"])
        false_alarm = perfect.copy()
        false_alarm[6] = [0, 0, 0, 1]
        alarm_gate = object_type_goal_gate(
            false_alarm, labels, clip_ids, rows, 0.8,
            ["rifle_replica", "pistol_replica"], minimum_events_per_type=2,
        )
        self.assertFalse(alarm_gate["passed"])
        self.assertEqual(alarm_gate["by_object_type"]["pistol_replica"]
                         ["negative_review_false_alarm_rates"]["firearm_carrying"], 0.5)
        without_pistol_carry = np.array([index for index in range(12) if index not in (6, 7)])
        self.assertFalse(object_type_goal_gate(
            perfect[without_pistol_carry], labels[without_pistol_carry],
            [clip_ids[index] for index in without_pistol_carry],
            [rows[index] for index in without_pistol_carry], 0.8,
            ["rifle_replica", "pistol_replica"], minimum_events_per_type=2,
        )["passed"])

    def test_subgroup_report_keeps_held_out_subjects_separate(self):
        rows = [dict(clip_id="one", subject_id="person_A"),
                dict(clip_id="two", subject_id="person_B")]
        probs = np.array([[0, 0, 0, 1], [0, 0, 1, 0]], dtype=float)
        result = subgroup_metrics(probs, np.array([3, 2]), ["one", "two"], rows,
                                  "subject_id", 0.8)
        self.assertEqual(result["person_A"]["camera_aim_class_recall"], 1.0)
        self.assertIsNone(result["person_B"]["camera_aim_class_recall"])

    def test_clip_inference_uses_camera_class_and_never_clears_scene(self):
        result = interpret_clip(np.array([0.01, 0.02, 0.07, 0.90]), {"threshold": 0.80})
        self.assertEqual(result["top_class"], "aim_at_camera")
        self.assertTrue(result["camera_aim_review_requested"])
        self.assertFalse(result["scene_cleared"])
        elsewhere = interpret_clip(np.array([0.02, 0.02, 0.90, 0.06]), {"threshold": 0.80})
        self.assertFalse(elsewhere["camera_aim_review_requested"])
        self.assertTrue(elsewhere["human_review_required"])

    def test_clip_inference_refuses_missing_untrained_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(FileNotFoundError, "training has not completed"):
                CameraTargetPredictor(Path(temporary) / "model.pt", "cpu")

    def test_clip_inference_software_path_with_temporary_random_weights(self):
        """Only a software smoke test; random weights are not a task model."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = models.resnet18(weights=None)
            model.fc = torch.nn.Linear(model.fc.in_features, len(MODEL_CLASSES))
            checkpoint = root / "model.pt"
            torch.save({"task": "camera_target_rgb_classification", "classes": list(MODEL_CLASSES),
                        "input": "RGB full image", "image_size": 64,
                        "model_state": model.state_dict(),
                        "calibration": {"temperature": 1.0},
                        "review_gate": {"threshold": 0.8}}, checkpoint)
            Path(str(checkpoint) + ".json").write_text(json.dumps(checkpoint_digest(checkpoint)))
            frames = [root / f"frame_{index}.jpg" for index in range(2)]
            for index, frame in enumerate(frames):
                Image.new("RGB", (96, 96), (80 + index, 90, 100)).save(frame)
            result = CameraTargetPredictor(checkpoint, "cpu")(frames)
            self.assertEqual(result["frame_count"], 2)
            self.assertFalse(result["scene_cleared"])


if __name__ == "__main__":
    unittest.main()
