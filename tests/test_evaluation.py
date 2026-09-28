import json
import tempfile
import unittest
from pathlib import Path

from omni_safety.evaluation import (
    evaluate_prediction_records,
    load_prediction_records,
    write_evaluation_report,
)
from omni_safety.metrics import binary_roc_auc, confusion_matrix, multiclass_brier_score


def record(sample_id, truth, prediction, directed, direction_probability):
    probabilities = {label: 0.025 for label in ("neutral", "carrying", "pointing_like", "aiming_like", "unknown")}
    probabilities[prediction] = 0.9
    return {
        "sample_id": sample_id,
        "subject_id": f"subject-{sample_id}",
        "scene_id": f"scene-{sample_id}",
        "split": "test",
        "truth_action": truth,
        "predicted_action": prediction,
        "action_probabilities": probabilities,
        "truth_uav_directed": directed,
        "uav_directed_probability": direction_probability,
        "predicted_direction_enu": [1, 0, 0],
        "truth_direction_enu": [1, 0, 0],
        "latency_ms": 42.0,
        "recognition_delay_ms": 150.0,
        "conditions": {"distance_band": "near", "fisheye_radius_band": "edge"},
    }


class EvaluationTests(unittest.TestCase):
    def test_known_metrics(self) -> None:
        self.assertEqual(confusion_matrix(["a", "b"], ["a", "a"], ["a", "b"]), ((1, 0), (1, 0)))
        self.assertEqual(binary_roc_auc([0.1, 0.9], [False, True]), 1.0)
        self.assertEqual(multiclass_brier_score([[1.0, 0.0]], [0]), 0.0)

    def test_report_is_json_finite_and_stratified(self) -> None:
        records = (
            record("1", "neutral", "neutral", False, 0.1),
            record("2", "aiming_like", "aiming_like", True, 0.9),
        )
        report = evaluate_prediction_records(records)
        self.assertEqual(report["sample_count"], 2)
        self.assertEqual(report["uav_direction"]["roc_auc"], 1.0)
        self.assertIn("edge", report["stratified_action"]["fisheye_radius_band"])
        json.dumps(report, allow_nan=False)

    def test_loader_and_output_are_project_contained(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_path = root / "data/predictions.jsonl"
            input_path.parent.mkdir()
            input_path.write_text(json.dumps(record("1", "neutral", "neutral", False, 0.1)) + "\n")
            records = load_prediction_records(input_path, root)
            report = evaluate_prediction_records(records)
            output = root / "logs/evaluation/report.json"
            write_evaluation_report(output, report, root)
            self.assertTrue(output.is_file())
            with self.assertRaises(ValueError):
                write_evaluation_report(root / "outside.json", report, root)


if __name__ == "__main__":
    unittest.main()
