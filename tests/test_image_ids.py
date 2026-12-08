from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from src.detection.image_ids import (
    image_id_for_path,
    image_id_from_relative_path,
    normalize_relative_path,
)


class NormalizeRelativePathTests(unittest.TestCase):
    def test_posix_path_is_unchanged(self):
        self.assertEqual(normalize_relative_path("race/day1/photo.jpg"), "race/day1/photo.jpg")

    def test_windows_separators_become_posix(self):
        self.assertEqual(normalize_relative_path(r"race\day1\photo.jpg"), "race/day1/photo.jpg")

    def test_mixed_separators_are_normalized(self):
        self.assertEqual(normalize_relative_path(r"race/day1\photo.jpg"), "race/day1/photo.jpg")

    def test_redundant_separators_are_collapsed(self):
        self.assertEqual(normalize_relative_path("race//day1///photo.jpg"), "race/day1/photo.jpg")

    def test_current_directory_components_are_collapsed(self):
        self.assertEqual(normalize_relative_path("./race/./photo.jpg"), "race/photo.jpg")

    def test_unicode_is_normalized_to_nfc(self):
        composed = "caf\u00e9/photo.jpg"
        decomposed = "cafe\u0301/photo.jpg"
        self.assertEqual(normalize_relative_path(composed), normalize_relative_path(decomposed))

    def test_empty_path_is_rejected(self):
        with self.assertRaises(ValueError):
            normalize_relative_path("")

    def test_dot_path_is_rejected(self):
        with self.assertRaises(ValueError):
            normalize_relative_path(".")

    def test_posix_absolute_path_is_rejected(self):
        with self.assertRaises(ValueError):
            normalize_relative_path("/data/race/photo.jpg")

    def test_windows_drive_path_is_rejected(self):
        with self.assertRaises(ValueError):
            normalize_relative_path(r"C:\data\race\photo.jpg")

    def test_unc_path_is_rejected(self):
        with self.assertRaises(ValueError):
            normalize_relative_path(r"\\server\share\photo.jpg")

    def test_parent_traversal_is_rejected(self):
        for path in ("../photo.jpg", "race/../../photo.jpg", r"race\..\photo.jpg"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                normalize_relative_path(path)

    def test_nul_byte_is_rejected(self):
        with self.assertRaises(ValueError):
            normalize_relative_path("race/photo\x00.jpg")


class ImageIdTests(unittest.TestCase):
    def test_id_is_sha256_of_normalized_utf8_path(self):
        path = "race/day1/photo.jpg"
        expected = hashlib.sha256(path.encode("utf-8")).hexdigest()
        self.assertEqual(image_id_from_relative_path(path), expected)

    def test_id_is_64_lowercase_hex_characters(self):
        image_id = image_id_from_relative_path("photo.jpg")
        self.assertEqual(len(image_id), 64)
        self.assertRegex(image_id, r"^[0-9a-f]{64}$")

    def test_windows_and_posix_paths_produce_same_id(self):
        self.assertEqual(
            image_id_from_relative_path(r"race\day1\photo.jpg"),
            image_id_from_relative_path("race/day1/photo.jpg"),
        )

    def test_repeated_calls_are_deterministic(self):
        path = "race/photo.jpg"
        self.assertEqual(image_id_from_relative_path(path), image_id_from_relative_path(path))

    def test_different_relative_paths_produce_different_ids(self):
        self.assertNotEqual(
            image_id_from_relative_path("race1/photo.jpg"),
            image_id_from_relative_path("race2/photo.jpg"),
        )

    def test_absolute_root_does_not_affect_relative_path_id(self):
        self.assertEqual(
            image_id_from_relative_path("day1/photo.jpg"),
            image_id_from_relative_path("day1\\photo.jpg"),
        )

    def test_file_inside_dataset_root_gets_relative_id(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image = root / "race" / "photo.jpg"
            image.parent.mkdir()
            image.write_bytes(b"not needed for path-based ID")
            self.assertEqual(image_id_for_path(image, root), image_id_from_relative_path("race/photo.jpg"))

    def test_file_need_not_exist(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self.assertEqual(
                image_id_for_path(root / "future" / "photo.jpg", root),
                image_id_from_relative_path("future/photo.jpg"),
            )

    def test_file_outside_dataset_root_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "dataset"
            outside = Path(temp_dir) / "photo.jpg"
            with self.assertRaises(ValueError):
                image_id_for_path(outside, root)

    def test_symlink_resolving_outside_dataset_root_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            root = base / "dataset"
            root.mkdir()
            outside = base / "outside.jpg"
            outside.write_bytes(b"x")
            link = root / "link.jpg"
            try:
                link.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation is not available on this system")
            with self.assertRaises(ValueError):
                image_id_for_path(link, root)


if __name__ == "__main__":
    unittest.main()
