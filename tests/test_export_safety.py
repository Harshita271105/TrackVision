"""Regression tests for non-destructive TrackVision export behavior."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.export.organizer import _transfer_file, export_outputs


class ExportSafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.input_dir = self.root / "input"
        self.input_dir.mkdir()
        self.source = self.input_dir / "photo.jpg"
        self.source.write_bytes(b"trackvision-test-image")

        image = SimpleNamespace(
            image_id="image-1",
            relative_path="photo.jpg",
            filename="photo.jpg",
            processing_status="ok",
            review_status="pending",
            is_duplicate_content=False,
            duplicate_of=None,
            error=None,
        )
        self.session = SimpleNamespace(
            input_dir=str(self.input_dir),
            output_dir=str(self.root / "job"),
            images={image.image_id: image},
            clusters={},
            image_routing=lambda _image_id: ("Unsorted", ()),
            entities_for_image=lambda _image_id: [],
            entities_for_cluster=lambda _cluster_id: [],
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_first_export_uses_requested_directory_and_verifies_file(self) -> None:
        requested = self.root / "TrackVision_Output"

        summary = export_outputs(
            self.session,
            export_root=requested,
            copy_mode="copy",
            generate_contact_sheets=False,
        )

        output = Path(summary.export_root)
        exported = output / "Unsorted" / "photo.jpg"
        self.assertEqual(output, requested)
        self.assertTrue(exported.is_file())
        self.assertEqual(exported.stat().st_size, self.source.stat().st_size)
        self.assertEqual(exported.read_bytes(), self.source.read_bytes())
        self.assertTrue((output / "Reports" / "export_status.json").is_file())
        self.assertEqual(self.source.read_bytes(), b"trackvision-test-image")

    def test_existing_export_is_preserved_and_new_export_gets_new_directory(self) -> None:
        requested = self.root / "TrackVision_Output"
        requested.mkdir()
        sentinel = requested / "keep-this-file.txt"
        sentinel.write_text("previous valid export", encoding="utf-8")

        summary = export_outputs(
            self.session,
            export_root=requested,
            copy_mode="copy",
            generate_contact_sheets=False,
        )

        new_output = Path(summary.export_root)
        self.assertNotEqual(new_output, requested)
        self.assertTrue(sentinel.is_file())
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "previous valid export")
        self.assertTrue((new_output / "Unsorted" / "photo.jpg").is_file())
        self.assertTrue((new_output / "Reports" / "export_status.json").is_file())

    def test_copy_verification_rejects_wrong_destination_size(self) -> None:
        destination = self.root / "bad-copy.jpg"

        def write_wrong_size(_src: Path, dst: Path) -> None:
            Path(dst).write_bytes(b"x")

        with patch("src.export.organizer.shutil.copy2", side_effect=write_wrong_size):
            with self.assertRaisesRegex(OSError, "file sizes differ"):
                _transfer_file(self.source, destination, copy_mode="copy")


if __name__ == "__main__":
    unittest.main()
