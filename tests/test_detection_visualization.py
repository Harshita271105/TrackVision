"""Tests for production detection visualization."""

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.detection.schemas import Detection
from src.detection.visualization import draw_detections, save_annotated_image


class DrawDetectionsTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (120, 80), "white")
        self.detections = (
            Detection(label_id=0, label="person", score=0.91, box=(10, 12, 55, 70)),
            Detection(label_id=3, label="motorbike", score=0.87, box=(60, 20, 110, 72)),
        )

    def tearDown(self):
        self.image.close()

    def test_returns_annotated_copy(self):
        result = draw_detections(self.image, self.detections)
        try:
            self.assertIsNot(result, self.image)
            self.assertEqual(result.mode, "RGB")
            self.assertEqual(result.size, self.image.size)
            self.assertEqual(self.image.getpixel((10, 12)), (255, 255, 255))
        finally:
            result.close()

    def test_draws_box_outline(self):
        result = draw_detections(self.image, self.detections)
        try:
            self.assertNotEqual(result.getpixel((10, 12)), (255, 255, 255))
            self.assertNotEqual(result.getpixel((60, 20)), (255, 255, 255))
        finally:
            result.close()

    def test_empty_detections_returns_copy(self):
        result = draw_detections(self.image, ())
        try:
            self.assertIsNot(result, self.image)
            self.assertEqual(result.getpixel((5, 5)), (255, 255, 255))
        finally:
            result.close()

    def test_can_hide_scores(self):
        result = draw_detections(self.image, self.detections, show_score=False)
        result.close()

    def test_rejects_invalid_image(self):
        with self.assertRaises(TypeError):
            draw_detections("not an image", self.detections)

    def test_rejects_invalid_line_width(self):
        for value in (0, -1, 1.5, True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    draw_detections(self.image, self.detections, line_width=value)

    def test_clamps_coordinates_to_image_bounds(self):
        detection = Detection(
            label_id=3, label="motorbike", score=0.8, box=(-10, -5, 500, 500)
        )
        result = draw_detections(self.image, (detection,))
        try:
            self.assertEqual(result.size, self.image.size)
            self.assertNotEqual(result.getpixel((0, 0)), (255, 255, 255))
        finally:
            result.close()

    def test_skips_zero_area_boxes(self):
        detection = Detection(
            label_id=3, label="motorbike", score=0.8, box=(20, 20, 20, 50)
        )
        result = draw_detections(self.image, (detection,))
        try:
            self.assertEqual(result.getpixel((20, 20)), (255, 255, 255))
        finally:
            result.close()


class SaveAnnotatedImageTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (100, 60), "white")
        self.detections = (
            Detection(label_id=0, label="person", score=0.9, box=(5, 5, 50, 50)),
        )

    def tearDown(self):
        self.image.close()

    def test_saves_image_and_creates_parent_directories(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / "nested" / "annotated.png"
            returned = save_annotated_image(self.image, self.detections, target)
            self.assertTrue(target.is_file())
            self.assertEqual(returned, target.resolve())
            with Image.open(target) as saved:
                self.assertEqual(saved.size, self.image.size)
                self.assertEqual(saved.mode, "RGB")

    def test_supports_jpeg(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / "annotated.jpg"
            save_annotated_image(self.image, self.detections, target)
            with Image.open(target) as saved:
                self.assertEqual(saved.format, "JPEG")

    def test_rejects_unsupported_extension(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / "annotated.gif"
            with self.assertRaises(ValueError):
                save_annotated_image(self.image, self.detections, target)


if __name__ == "__main__":
    unittest.main()
