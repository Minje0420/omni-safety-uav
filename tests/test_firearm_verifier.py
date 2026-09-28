import unittest

from omni_safety.firearm_verifier import (
    binary_metrics,
    calibrate_threshold,
    parse_bbox_xywh,
    verified_object_confidence,
)


class FirearmVerifierTests(unittest.TestCase):
    def test_bbox_parser_rejects_empty_boxes(self) -> None:
        self.assertEqual(parse_bbox_xywh("1,2,3,4"), (1.0, 2.0, 3.0, 4.0))
        with self.assertRaises(ValueError):
            parse_bbox_xywh("1,2,0,4")

    def test_threshold_calibration_respects_minimum_recall(self) -> None:
        probabilities = [0.95, 0.80, 0.70, 0.60, 0.55, 0.20, 0.10]
        labels = [1, 1, 1, 1, 0, 0, 0]
        result = calibrate_threshold(probabilities, labels, minimum_recall=0.75)
        self.assertGreaterEqual(result.recall, 0.75)
        self.assertEqual(result.threshold, 0.70)
        self.assertEqual(result.specificity, 1.0)

    def test_binary_metrics_counts_false_positives(self) -> None:
        result = binary_metrics([0.9, 0.8, 0.1], [1, 0, 0], 0.5)
        self.assertEqual(result.true_positive, 1)
        self.assertEqual(result.false_positive, 1)
        self.assertEqual(result.true_negative, 1)

    def test_verifier_rejects_lookalike_and_scales_accepted_confidence(self) -> None:
        self.assertIsNone(verified_object_confidence(0.9, 0.4, 0.5))
        self.assertAlmostEqual(verified_object_confidence(0.9, 0.8, 0.5), 0.72)


if __name__ == "__main__":
    unittest.main()
