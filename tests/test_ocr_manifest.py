
"""Tests for the independent OCR manifest."""

import json
import tempfile
import unittest
from pathlib import Path

from src.ocr.manifest import (
    OCRCropRecord,
    OCRManifest,
    OCRManifestConfig,
)
from src.ocr.schemas import OCRTextRegion, RaceNumberCandidate


IMAGE_ID = "a" * 64
CROP_ID = "b" * 64


class OCRManifestTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.path = Path(self.temp_dir.name) / "ocr_results.jsonl"
        self.config = OCRManifestConfig()

    def make_record(self, status="ok", error=None):
        regions = ()
        candidates = ()

        if status == "ok":
            box = ((0, 0), (50, 0), (50, 20), (0, 20))
            regions = (OCRTextRegion("46", 0.95, box),)
            candidates = (RaceNumberCandidate("46", 0.95, 0, "46"),)

        return OCRCropRecord(
            crop_id=CROP_ID,
            image_id=IMAGE_ID,
            source_path="race_09.jpeg",
            crop_path=f"{IMAGE_ID}/{IMAGE_ID}_det-0000_motorbike.jpg",
            detection_index=0,
            regions=regions,
            candidates=candidates,
            status=status,
            error=error,
        )

    def test_creates_manifest_header(self):
        OCRManifest(self.path, self.config)
        header = json.loads(self.path.read_text().splitlines()[0])

        self.assertEqual(header["record_type"], "trackvision_ocr_manifest")
        self.assertEqual(header["config_sha256"], self.config.fingerprint)

    def test_appends_and_reloads_successful_record(self):
        manifest = OCRManifest(self.path, self.config)
        manifest.append(self.make_record())

        reloaded = OCRManifest(self.path, self.config)

        self.assertEqual(len(reloaded.records), 1)
        self.assertEqual(
            reloaded.latest_records[CROP_ID].candidates[0].number, "46"
        )

    def test_successful_crop_is_not_processed_again(self):
        manifest = OCRManifest(self.path, self.config)
        manifest.append(self.make_record())

        self.assertFalse(manifest.should_process(CROP_ID))

        with self.assertRaises(ValueError):
            manifest.append(self.make_record())

    def test_failed_crop_can_be_retried(self):
        manifest = OCRManifest(self.path, self.config)
        manifest.append(
            self.make_record(status="error", error="OCR failed")
        )

        self.assertTrue(manifest.should_process(CROP_ID))

        manifest.append(self.make_record())

        self.assertFalse(manifest.should_process(CROP_ID))
        self.assertEqual(len(manifest.records), 2)

    def test_rejects_configuration_mismatch(self):
        OCRManifest(self.path, self.config)
        different_config = OCRManifestConfig(min_confidence=0.5)

        with self.assertRaises(ValueError):
            OCRManifest(self.path, different_config)

    def test_rejects_invalid_crop_path(self):
        with self.assertRaises(ValueError):
            OCRCropRecord(
                crop_id=CROP_ID,
                image_id=IMAGE_ID,
                source_path="race_09.jpeg",
                crop_path="../outside.jpg",
                detection_index=0,
            )

    def test_recovers_truncated_final_line(self):
        manifest = OCRManifest(self.path, self.config)
        manifest.append(self.make_record())

        with self.path.open("ab") as handle:
            handle.write(b'{"incomplete":')

        recovered = OCRManifest(self.path, self.config)

        self.assertEqual(len(recovered.records), 1)
        self.assertFalse(recovered.should_process(CROP_ID))
        self.assertTrue(self.path.read_bytes().endswith(b"\n"))

    def test_error_record_requires_message(self):
        with self.assertRaises(ValueError):
            self.make_record(status="error")

    def test_config_fingerprint_is_deterministic(self):
        another = OCRManifestConfig(
            engine_id="easyocr-1.7.2",
            languages=("en",),
            min_confidence=0.20,
        )

        self.assertEqual(self.config.fingerprint, another.fingerprint)


if __name__ == "__main__":
    unittest.main()
