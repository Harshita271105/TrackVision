"""Unit tests for experiments/rtdetr_probe/probe_output.py."""

import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "rtdetr_probe"))

from PIL import Image  # noqa: E402
from probe_output import auto_display_scale, build_output_path, save_image  # noqa: E402


class TestAutoDisplayScale(unittest.TestCase):
    def test_small_image_is_enlarged_to_target_long_side(self):
        self.assertTrue(math.isclose(auto_display_scale(120, 67), 800 / 120))

    def test_long_side_may_be_the_height(self):
        self.assertTrue(math.isclose(auto_display_scale(67, 120), 800 / 120))

    def test_large_image_is_not_shrunk(self):
        self.assertEqual(auto_display_scale(6000, 4000), 1.0)

    def test_image_exactly_at_target_is_unchanged(self):
        self.assertEqual(auto_display_scale(800, 300), 1.0)

    def test_custom_target(self):
        self.assertEqual(auto_display_scale(100, 50, target_long_side=500), 5.0)

    def test_invalid_values_raise(self):
        for width, height, target in ((0, 10, 800), (10, 0, 800), (-1, 5, 800), (10, 10, 0)):
            with self.subTest(width=width, height=height, target=target):
                with self.assertRaises(ValueError):
                    auto_display_scale(width, height, target)


class TestBuildOutputPath(unittest.TestCase):
    def test_basic_name(self):
        path = build_output_path("output", "data/raw/race_01.jpeg", 0.3)
        self.assertEqual(path, Path("output") / "rtdetr_probe_race_01_thr0.30.png")

    def test_threshold_is_shown_with_two_decimals(self):
        self.assertTrue(build_output_path("output", "a.jpg", 0.1).name.endswith("_thr0.10.png"))

    def test_unsafe_characters_are_replaced(self):
        path = build_output_path("output", "my photo (1).jpg", 0.3)
        self.assertEqual(path.name, "rtdetr_probe_my_photo_1_thr0.30.png")

    def test_empty_stem_falls_back_to_image(self):
        path = build_output_path("output", "!!!.jpg", 0.3)
        self.assertEqual(path.name, "rtdetr_probe_image_thr0.30.png")

    def test_only_the_file_stem_is_used(self):
        path = build_output_path("out", Path("a") / "b" / "c.png", 0.5)
        self.assertEqual(path, Path("out") / "rtdetr_probe_c_thr0.50.png")

    def test_custom_suffix(self):
        self.assertTrue(build_output_path("out", "a.jpg", 0.3, suffix=".jpg").name.endswith(".jpg"))

    def test_suffix_without_dot_raises(self):
        with self.assertRaises(ValueError):
            build_output_path("out", "a.jpg", 0.3, suffix="png")


class TestSaveImage(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_creates_missing_folders_and_writes_a_readable_image(self):
        target = self.root / "a" / "b" / "x.png"
        returned = save_image(Image.new("RGB", (30, 20), (255, 0, 0)), target)
        self.assertEqual(returned, target)
        self.assertTrue(target.is_file())
        with Image.open(target) as img:
            self.assertEqual(img.size, (30, 20))
            self.assertEqual(img.convert("RGB").getpixel((0, 0)), (255, 0, 0))

    def test_existing_file_is_overwritten(self):
        target = self.root / "x.png"
        save_image(Image.new("RGB", (10, 10), (255, 0, 0)), target)
        save_image(Image.new("RGB", (10, 10), (0, 0, 255)), target)
        with Image.open(target) as img:
            self.assertEqual(img.convert("RGB").getpixel((0, 0)), (0, 0, 255))

    def test_unknown_extension_raises(self):
        with self.assertRaises(ValueError):
            save_image(Image.new("RGB", (5, 5)), self.root / "x.notanimage")


if __name__ == "__main__":
    unittest.main()