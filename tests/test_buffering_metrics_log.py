import json
import tempfile
import unittest
from pathlib import Path

from omni_safety.buffering import LatestFrameBuffer
from omni_safety.experiment_log import ExperimentLogger
from omni_safety.metrics import (
    brier_score,
    classification_report,
    expected_calibration_error,
    latency_percentiles,
)


class BufferingMetricsLogTests(unittest.TestCase):
    def test_latest_buffer_drops_backlog_and_reordered_frames(self) -> None:
        buffer: LatestFrameBuffer[str] = LatestFrameBuffer()
        self.assertTrue(buffer.put(1, "old"))
        self.assertTrue(buffer.put(2, "latest"))
        self.assertFalse(buffer.put(1, "reordered"))
        self.assertEqual(buffer.take(), (2, "latest"))
        self.assertEqual(buffer.stats.dropped_replaced, 1)
        self.assertEqual(buffer.stats.rejected_reordered, 1)

    def test_wait_take_returns_latest_item(self) -> None:
        buffer: LatestFrameBuffer[str] = LatestFrameBuffer()
        buffer.put(1, "old")
        buffer.put(2, "latest")
        self.assertEqual(buffer.wait_take(0.01), (2, "latest"))

    def test_metrics_have_known_values(self) -> None:
        report = classification_report(
            ["neutral", "aiming", "aiming"],
            ["neutral", "neutral", "aiming"],
            ["neutral", "aiming"],
        )
        self.assertAlmostEqual(report["accuracy"], 2 / 3)
        self.assertGreater(report["macro_f1"], 0.0)
        self.assertAlmostEqual(brier_score([0.0, 1.0], [False, True]), 0.0)
        self.assertAlmostEqual(expected_calibration_error([1.0, 1.0], [True, True]), 0.0)
        self.assertEqual(latency_percentiles([1.0, 2.0, 3.0])["max_ms"], 3.0)

    def test_experiment_logger_writes_inside_selected_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            logger = ExperimentLogger(root, "run-001", {"config": "test"})
            logger.append("transition", 100, {"from": "NORMAL", "to": "CAUTION"})
            logger.write_summary({"events": 1})
            records = logger.events_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(json.loads(records[0])["event_type"], "transition")
            self.assertTrue((root / "run-001" / "summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
