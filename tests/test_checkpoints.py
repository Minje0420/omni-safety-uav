import tempfile
import unittest
from pathlib import Path

from omni_safety.checkpoints import promote_best_checkpoint


class CheckpointTests(unittest.TestCase):
    def test_promotes_only_unique_best_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "models/trained/rtmdet_tiny_youtube_gdd"
            directory.mkdir(parents=True)
            source = directory / "best_coco_bbox_mAP_epoch_10.pth"
            source.write_bytes(b"checkpoint")
            destination = promote_best_checkpoint(root, "detector")
            self.assertEqual(destination.read_bytes(), b"checkpoint")
            self.assertTrue((directory / "best.pth.json").is_file())

    def test_ambiguous_best_checkpoints_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "models/trained/tsm_r50_firearm_actions"
            directory.mkdir(parents=True)
            (directory / "best_a.pth").write_bytes(b"a")
            (directory / "best_b.pth").write_bytes(b"b")
            with self.assertRaisesRegex(RuntimeError, "exactly one"):
                promote_best_checkpoint(root, "action")

    def test_fisheye_detector_has_an_independent_stable_path(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "models/trained/rtmdet_tiny_youtube_gdd_fisheye_360"
            directory.mkdir(parents=True)
            (directory / "best_coco_bbox_mAP_epoch_5.pth").write_bytes(b"fisheye")
            destination = promote_best_checkpoint(root, "fisheye_detector")
            self.assertEqual(destination, directory / "best.pth")
            self.assertEqual(destination.read_bytes(), b"fisheye")


if __name__ == "__main__":
    unittest.main()
