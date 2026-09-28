import tempfile
import unittest
from pathlib import Path

from omni_safety.model_data import jpeg_dimensions, parse_yolo_boxes


class ModelDataTests(unittest.TestCase):
    def test_jpeg_dimensions_are_read_without_gpu_or_image_library(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tiny.jpg"
            path.write_bytes(
                b"\xff\xd8"
                b"\xff\xc0\x00\x11\x08\x00\x02\x00\x03\x03"
                b"\x01\x11\x00\x02\x11\x00\x03\x11\x00"
                b"\xff\xd9"
            )
            self.assertEqual(jpeg_dimensions(path), (3, 2))

    def test_yolo_boxes_convert_to_clipped_coco_xywh(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "label.txt"
            path.write_text("0 0.5 0.5 0.5 0.5\n1 0.0 0.0 0.2 0.2\n")
            boxes = parse_yolo_boxes(path, 100, 200)
            self.assertEqual(boxes[0], (1, 25.0, 50.0, 50.0, 100.0))
            self.assertEqual(boxes[1], (2, 0.0, 0.0, 10.0, 20.0))

    def test_invalid_yolo_category_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "label.txt"
            path.write_text("9 0.5 0.5 0.1 0.1\n")
            with self.assertRaisesRegex(ValueError, "category"):
                parse_yolo_boxes(path, 100, 100)


if __name__ == "__main__":
    unittest.main()
