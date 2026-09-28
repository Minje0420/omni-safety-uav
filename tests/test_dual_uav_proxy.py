"""Auxiliary UAV object-presence audit must not inflate correlated support."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_dual_uav_proxy import discover_viewpoints, summarize


class DualUavProxyTests(unittest.TestCase):
    def test_capture_group_counts_once_across_synchronized_drone_views(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            names = [
                ("drone1", "45", "real_scene_clip_001", 0.9),
                ("drone2", "45", "real_scene_clip_001", 0.7),
                ("drone1", "90", "real_scene_clip_001", 0.8),
                ("drone1", "45", "falso_scene_clip_001", 0.1),
                ("drone2", "45", "falso_scene_clip_001", 0.2),
            ]
            frame_rows = []
            for drone, angle, recording, probability in names:
                directory = root / drone / angle / recording
                directory.mkdir(parents=True)
                image = directory / "frame_0000.jpg"
                image.write_bytes(b"fixture")
                frame_rows.append({
                    "viewpoint_id": str(directory.relative_to(root)),
                    "capture_group_id": f"{angle}/{recording}",
                    "source_category": recording.split("_", 1)[0],
                    "replica_probability": probability,
                    "predicted_replica": probability >= 0.5,
                    "person_found": True,
                })
            viewpoints = discover_viewpoints(root)
            report = summarize(viewpoints, frame_rows)
            self.assertEqual(report["frame_metrics"]["count"], 5)
            self.assertEqual(report["viewpoint_metrics"]["count"], 5)
            self.assertEqual(report["capture_group_metrics"]["count"], 3)
            self.assertEqual(report["capture_group_metrics"]["accuracy"], 1.0)
            self.assertEqual({row["viewpoints"] for row in report["capture_groups"]}, {1, 2})


if __name__ == "__main__":
    unittest.main()
