import unittest
from pathlib import Path

from omni_safety.synthetic_validation import validate_fisheye_detection_dataset


ROOT = Path(__file__).resolve().parents[1]


class SyntheticValidationTests(unittest.TestCase):
    def test_checked_in_workspace_synthetic_dataset_is_structurally_valid(self) -> None:
        self.assertEqual(validate_fisheye_detection_dataset(ROOT), ())


if __name__ == "__main__":
    unittest.main()
