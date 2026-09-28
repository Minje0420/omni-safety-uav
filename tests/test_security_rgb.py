"""Regression checks for dataset leakage and civilian-negative alert calibration."""

import importlib.util
import sys
import unittest
from pathlib import Path

from security_rgb import action_class

AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ("torch", "torchvision", "numpy", "cv2"))


class SecurityRGBTaxonomyTests(unittest.TestCase):
    def test_phone_recording_is_not_a_firearm_aiming_label(self):
        # Existing generic action labels merged some everyday and firearm actions.
        self.assertEqual(action_class("N8"), "ordinary")
        self.assertEqual(action_class("N9"), "ordinary")
        self.assertEqual(action_class("N12"), "ordinary")
        self.assertEqual(action_class("PCH1"), "firearm_carrying")
        self.assertEqual(action_class("PAH6"), "aiming_like")
        self.assertIsNone(action_class("PAH9"))


@unittest.skipUnless(AVAILABLE, "requires the project GPU conda environment")
class SecurityRGBCalibrationTests(unittest.TestCase):
    def test_same_person_across_split_is_rejected_even_if_different_location(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from prepare_security_rgb import validate_records

        rows = [
            {"source": "firearm_actions_v2", "group": f"clip-{index}", "subject": "V1", "location": f"P{index}", "sha256": str(index), "split": split, "label": "ordinary"}
            for index, split in enumerate(("train", "test"))
        ]
        with self.assertRaisesRegex(ValueError, "person leakage"):
            validate_records(rows)

    def test_source_group_may_not_cross_splits(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from prepare_security_rgb import validate_records

        rows = [{"source": "sohas_everyday", "group": "same-scene", "sha256": str(index),
                 "subject": None, "split": split, "label": "ordinary"}
                for index, split in enumerate(("train", "test"))]
        with self.assertRaisesRegex(ValueError, "source group leakage"):
            validate_records(rows)

    def test_identical_image_may_not_cross_splits(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from prepare_security_rgb import validate_records

        rows = [{"source": "sohas_everyday", "group": str(index), "sha256": "same-image",
                 "subject": None, "split": split, "label": "ordinary"}
                for index, split in enumerate(("train", "test"))]
        with self.assertRaisesRegex(ValueError, "image hash leakage"):
            validate_records(rows)

    def test_many_easy_negatives_do_not_hide_action_negative_false_alarms(self):
        import numpy as np
        from security_rgb.model import select_alert_threshold

        probs = np.array([[0.99, 0.005, 0.005]] * 200 + [[0.15, 0.05, 0.8], [0.1, 0.7, 0.2], [0.02, 0.03, 0.95]])
        labels = np.array([0] * 201 + [1, 2])
        rows = [{"source": "sohas_everyday"}] * 200 + [{"source": "firearm_actions_v2"}] * 3
        gate = select_alert_threshold(probs, labels, rows)
        self.assertGreater(gate["threshold"], 0.8)
        self.assertEqual(gate["validation_aiming_recall"], 1.0)
        self.assertEqual(gate["validation_false_positive_rates"]["action_dataset_ordinary"], 0.0)

    def test_repeated_frames_are_also_reported_once_per_video(self):
        import numpy as np
        from security_rgb.model import detailed_report

        rows = [{"label": "ordinary", "source": "firearm_actions_v2", "group": "clip-one"}] * 12
        report = detailed_report(np.array([[0.9, 0.05, 0.05]] * 12), rows, 0.8)
        self.assertEqual(report["frame_or_image"]["sample_count"], 12)
        self.assertEqual(report["action_clip_mean_probability"]["sample_count"], 1)


@unittest.skipUnless(AVAILABLE, "requires the project GPU conda environment")
class SecurityRGBInferenceTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        self.metadata = {"minimum_label_confidence": 0.65,
                         "alert_gate": {"validation_aiming_recall": 0.7, "threshold": 0.8}}

    def test_carrying_requests_review_without_aiming_alarm(self):
        from predict_security_rgb import interpret

        result = interpret([0.01, 0.98, 0.01], self.metadata, None)
        self.assertEqual(result["label"], "firearm_carrying")
        self.assertTrue(result["human_review_required"])
        self.assertFalse(result["aiming_review_requested"])
        self.assertFalse(result["scene_cleared"])

    def test_low_confidence_remains_uncertain(self):
        from predict_security_rgb import interpret

        result = interpret([0.34, 0.33, 0.33], self.metadata, None)
        self.assertEqual(result["label"], "uncertain")
        self.assertIn("low_classification_confidence", result["review_reasons"])

    def test_negative_single_region_never_clears_other_people(self):
        from predict_security_rgb import interpret

        result = interpret([0.98, 0.01, 0.01], self.metadata,
                           {"person_found": True, "person_count": 2})
        self.assertTrue(result["human_review_required"])
        self.assertIn("multiple_people_only_one_region_classified", result["review_reasons"])
        self.assertFalse(result["scene_cleared"])

    def test_missing_person_requests_review(self):
        from predict_security_rgb import interpret

        result = interpret([0.98, 0.01, 0.01], self.metadata,
                           {"person_found": False, "person_count": 0})
        self.assertTrue(result["human_review_required"])

    def test_zero_recall_threshold_is_not_reported_as_useful(self):
        from predict_security_rgb import interpret

        self.metadata["alert_gate"]["validation_aiming_recall"] = 0
        result = interpret([0.01, 0.01, 0.98], self.metadata, None)
        self.assertFalse(result["useful_validation_alert_operating_point"])
        self.assertFalse(result["aiming_review_requested"])
        self.assertTrue(result["human_review_required"])

    def test_invalid_probability_is_rejected(self):
        from predict_security_rgb import interpret

        for values in ([0.5, 0.5, float("nan")], [0.1, 0.1, 0.1], [-1, 1, 1]):
            with self.assertRaises(ValueError):
                interpret(values, self.metadata, None)


if __name__ == "__main__":
    unittest.main()
