import json
import tempfile
import unittest
from pathlib import Path

from omni_safety.artifacts import load_artifact_lock


class ArtifactTests(unittest.TestCase):
    def test_pretrained_path_escape_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "models").mkdir()
            lock = root / "models/lock.json"
            lock.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "artifacts": [
                            {
                                "id": "bad",
                                "framework": "test",
                                "license": "test",
                                "source_url": "https://example.test/model",
                                "path": "outside/model.bin",
                                "size_bytes": 1,
                                "sha256": None,
                            }
                        ],
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "models/pretrained"):
                load_artifact_lock(lock, root)


if __name__ == "__main__":
    unittest.main()
