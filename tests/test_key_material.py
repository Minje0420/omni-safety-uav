import tempfile
import unittest
from pathlib import Path

from omni_safety.key_material import create_remote_shared_key


class KeyMaterialTests(unittest.TestCase):
    def test_key_is_project_contained_private_and_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = create_remote_shared_key(root)
            value = path.read_text(encoding="ascii").strip()
            self.assertEqual(len(value), 64)
            int(value, 16)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            with self.assertRaises(FileExistsError):
                create_remote_shared_key(root)
            self.assertEqual(path.read_text(encoding="ascii").strip(), value)

    def test_key_path_escape_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "escapes"):
                create_remote_shared_key(directory, "../remote.key")


if __name__ == "__main__":
    unittest.main()
