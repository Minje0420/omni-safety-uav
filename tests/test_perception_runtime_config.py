import json
import unittest
from pathlib import Path

from omni_safety.perception_runtime_config import (
    ACTION_CLASSES,
    check_perception_readiness,
    load_perception_runtime_config,
)


ROOT = Path(__file__).resolve().parents[1]


class PerceptionRuntimeConfigTests(unittest.TestCase):
    def test_default_config_is_valid_and_reports_only_real_missing_artifacts(self) -> None:
        config = load_perception_runtime_config(
            "config/perception.json", project_root=ROOT
        )
        result = check_perception_readiness(
            config, check_modules=False, require_calibration=False
        )
        required = (
            config.detector.config,
            config.detector.checkpoint,
            config.pose.config,
            config.pose.checkpoint,
            config.action.config,
            config.action.checkpoint,
            config.firearm_verifier.checkpoint,
            config.calibration_directory,
        )
        expected_missing = tuple(
            str(path.relative_to(ROOT)) for path in required if not path.exists()
        )
        self.assertEqual(result.missing_files, expected_missing)
        self.assertEqual(result.ready, not expected_missing)
        self.assertEqual(config.action.classes, ACTION_CLASSES)
        self.assertEqual(config.thresholds.action_inference_stride_frames, 3)

    def test_full_runtime_requires_a_real_calibration_json(self) -> None:
        config = load_perception_runtime_config(
            "config/perception.json", project_root=ROOT
        )
        result = check_perception_readiness(config, check_modules=False)
        self.assertFalse(result.ready)
        self.assertEqual(
            result.missing_calibrations, ("config/calibration/*.json",)
        )

    def test_model_path_escape_is_rejected(self) -> None:
        raw = json.loads((ROOT / "config/perception.json").read_text())
        raw["detector"]["checkpoint"] = "../outside.pth"
        path = ROOT / "config" / "perception-test-escape.json"
        try:
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "escapes project root"):
                load_perception_runtime_config(path, project_root=ROOT)
        finally:
            path.unlink(missing_ok=True)

    def test_action_class_order_cannot_silently_change(self) -> None:
        raw = json.loads((ROOT / "config/perception.json").read_text())
        raw["action"]["classes"] = list(reversed(raw["action"]["classes"]))
        path = ROOT / "config" / "perception-test-order.json"
        try:
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "action classes"):
                load_perception_runtime_config(path, project_root=ROOT)
        finally:
            path.unlink(missing_ok=True)

    def test_verifier_class_order_cannot_silently_change(self) -> None:
        raw = json.loads((ROOT / "config/perception.json").read_text())
        raw["firearm_verifier"]["classes"] = ["firearm", "lookalike"]
        path = ROOT / "config" / "perception-test-verifier-order.json"
        try:
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "verifier classes"):
                load_perception_runtime_config(path, project_root=ROOT)
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
