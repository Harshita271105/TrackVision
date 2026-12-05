import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, features

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from image_loader import (  # noqa: E402
    ImageLoader,
    load_oriented_image,
)


def noise_image(size=(64, 64)):
    """Random-noise RGB image, so compressed files are large enough to truncate."""
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(arr)


class TestImageLoader(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def scan(self, **kwargs):
        loader = ImageLoader(self.root, **kwargs)
        records = list(loader)
        return loader, records

    # ---- supported formats ------------------------------------------------ #
    def test_supported_formats_are_loaded(self):
        noise_image((40, 20)).save(self.root / "a.jpg")
        noise_image((40, 20)).save(self.root / "b.jpeg")
        noise_image((40, 20)).save(self.root / "c.png")
        expected = {"JPEG", "PNG"}
        if features.check("webp"):
            noise_image((40, 20)).save(self.root / "d.webp")
            expected.add("WEBP")

        loader, records = self.scan()

        self.assertEqual({r.format for r in records}, expected)
        for r in records:
            self.assertEqual((r.width, r.height), (40, 20))
        self.assertEqual(loader.summary.failed, 0)

    def test_uppercase_extension_is_accepted(self):
        noise_image().save(self.root / "SHOUT.JPG")
        _, records = self.scan()
        self.assertEqual([r.filename for r in records], ["SHOUT.JPG"])

    # ---- error handling --------------------------------------------------- #
    def test_corrupted_file_does_not_stop_the_run(self):
        (self.root / "bad.jpg").write_bytes(b"this is not an image")
        noise_image().save(self.root / "good.jpg")

        loader, records = self.scan()

        self.assertEqual([r.filename for r in records], ["good.jpg"])
        self.assertEqual(loader.summary.failed, 1)
        self.assertEqual(loader.failures[0].filename, "bad.jpg")

    def test_zero_byte_file_is_a_failure(self):
        (self.root / "empty.png").write_bytes(b"")
        loader, records = self.scan()
        self.assertEqual(records, [])
        self.assertEqual(loader.summary.failed, 1)

    def test_unsupported_extensions_are_skipped_not_failed(self):
        (self.root / "notes.txt").write_text("hello")
        noise_image().save(self.root / "pic.bmp")

        loader, records = self.scan()

        self.assertEqual(records, [])
        self.assertEqual(loader.summary.skipped_unsupported, 2)
        self.assertEqual(loader.summary.failed, 0)

    def test_real_format_is_reported_when_extension_lies(self):
        noise_image().save(self.root / "photo.jpg", format="PNG")
        _, records = self.scan()
        self.assertEqual(records[0].format, "PNG")

    def test_unsupported_real_format_is_a_failure(self):
        noise_image().save(self.root / "anim.png", format="GIF")
        loader, records = self.scan()
        self.assertEqual(records, [])
        self.assertEqual(loader.failures[0].error_type, "UnsupportedImageFormatError")

    def test_deep_validate_detects_truncated_jpeg(self):
        path = self.root / "cut.jpg"
        noise_image((256, 256)).save(path, format="JPEG")
        data = path.read_bytes()
        path.write_bytes(data[: int(len(data) * 0.4)])

        loader, records = self.scan(deep_validate=True)

        self.assertEqual(records, [])
        self.assertEqual(loader.summary.failed, 1)

    # ---- EXIF orientation ------------------------------------------------- #
    def _save_oriented_jpeg(self, name, orientation):
        # 40x20 image with a red block in the top-left corner.
        img = Image.new("RGB", (40, 20), (0, 0, 0))
        img.paste((255, 0, 0), (0, 0, 10, 10))
        exif = Image.Exif()
        exif[0x0112] = orientation
        path = self.root / name
        img.save(path, format="JPEG", quality=95, exif=exif)
        return path

    def test_exif_rotation_swaps_reported_dimensions(self):
        path = self._save_oriented_jpeg("rot6.jpg", 6)
        _, records = self.scan()
        self.assertEqual((records[0].width, records[0].height), (20, 40))
        self.assertEqual(records[0].exif_orientation, 6)

        with load_oriented_image(path) as img:
            self.assertEqual(img.size, (20, 40))
            # Orientation 6 moves the top-left block to the top-right.
            r, g, b = img.convert("RGB").getpixel((15, 5))
            self.assertGreater(r, 200)
            self.assertLess(g, 80)

    def test_orientation_without_rotation_keeps_dimensions(self):
        self._save_oriented_jpeg("rot3.jpg", 3)
        _, records = self.scan()
        self.assertEqual((records[0].width, records[0].height), (40, 20))

    # ---- scanning behaviour ----------------------------------------------- #
    def test_recursive_flag(self):
        sub = self.root / "sub"
        sub.mkdir()
        noise_image().save(sub / "x.png")

        _, flat = self.scan(recursive=False)
        _, deep = self.scan(recursive=True)

        self.assertEqual(len(flat), 0)
        self.assertEqual(len(deep), 1)

    def test_summary_counts_add_up(self):
        noise_image().save(self.root / "ok1.jpg")
        noise_image().save(self.root / "ok2.png")
        (self.root / "bad.jpg").write_bytes(b"junk")
        (self.root / "readme.txt").write_text("x")

        loader, _ = self.scan()
        s = loader.summary

        self.assertEqual(s.files_seen, 4)
        self.assertEqual((s.succeeded, s.failed, s.skipped_unsupported), (2, 1, 1))
        self.assertEqual(s.files_seen, s.succeeded + s.failed + s.skipped_unsupported)

    def test_empty_directory(self):
        loader, records = self.scan()
        self.assertEqual(records, [])
        self.assertEqual(loader.summary.files_seen, 0)

    def test_iteration_is_lazy(self):
        self.assertIsInstance(iter(ImageLoader(self.root)), types.GeneratorType)

    def test_second_iteration_resets_summary(self):
        noise_image().save(self.root / "a.png")
        loader = ImageLoader(self.root)
        list(loader)
        list(loader)
        self.assertEqual(loader.summary.succeeded, 1)

    def test_invalid_directory_raises(self):
        with self.assertRaises(FileNotFoundError):
            ImageLoader(self.root / "does_not_exist")
        file_path = self.root / "a.png"
        noise_image().save(file_path)
        with self.assertRaises(NotADirectoryError):
            ImageLoader(file_path)


if __name__ == "__main__":
    unittest.main()