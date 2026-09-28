import json
import tempfile
import unittest
from pathlib import Path

from omni_safety.dataset import load_dataset_manifest, validate_dataset


LABELS = ["neutral", "carrying", "pointing_like", "aiming_like", "unknown"]


class DatasetTests(unittest.TestCase):
    def test_subject_leakage_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            annotations = root / "annotations"
            raw = root / "raw"
            annotations.mkdir()
            raw.mkdir()
            (raw / "a.bin").write_bytes(b"a")
            (raw / "b.bin").write_bytes(b"b")
            payload = {
                "schema_version": 1,
                "name": "test",
                "version": "1",
                "license": "research",
                "source_url": "local",
                "labels": LABELS,
                "items": [
                    {"path": "../raw/a.bin", "split": "train", "subject_id": "s1", "scene_id": "c1"},
                    {"path": "../raw/b.bin", "split": "test", "subject_id": "s1", "scene_id": "c2"},
                ],
            }
            path = annotations / "manifest.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            manifest = load_dataset_manifest(path, root)
            errors = validate_dataset(manifest)
            self.assertTrue(any("subject leakage" in error for error in errors))

    def test_item_path_escape_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            annotations = root / "annotations"
            annotations.mkdir()
            payload = {
                "schema_version": 1,
                "name": "test",
                "version": "1",
                "license": "research",
                "source_url": "local",
                "labels": LABELS,
                "items": [
                    {"path": "../../outside.bin", "split": "train", "subject_id": "s1", "scene_id": "c1"}
                ],
            }
            path = annotations / "manifest.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "escapes data root"):
                load_dataset_manifest(path, root)


if __name__ == "__main__":
    unittest.main()

