
"""Tests for resumable OCR batch processing."""

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.detection.image_ids import image_id_from_relative_path
from src.detection.manifest import (
    DetectionManifest,
    ManifestConfig,
)
from src.detection.schemas import Detection, ImageDetectionRecord

from src.ocr.batch_runner import run_ocr_batch
from src.ocr.manifest import OCRManifest, OCRManifestConfig
from src.ocr.schemas import OCRTextRegion, RaceNumberCandidate
from src.ocr.recognizer import RaceNumberRecognition


class FakeRecognizer:
    def __init__(self, fail_count=0):
        self.min_confidence = 0.20
        self.fail_count = fail_count
        self.calls = 0

        box = ((0, 0), (50, 0), (50, 20), (0, 20))
        self.result = RaceNumberRecognition(
            regions=(OCRTextRegion("46", 0.95, box),),
            candidates=(RaceNumberCandidate("46", 0.95, 0, "46"),),
        )

    def recognize(self, image):
        self.calls += 1

        if self.calls <= self.fail_count:
            raise RuntimeError("Simulated OCR failure")

        return self.result


class OCRBatchRunnerTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.root = Path(self.temp_dir.name)
        self.crop_root = self.root / "crops"
        self.crop_root.mkdir()

        self.detection_path = self.root / "detections.jsonl"
        self.ocr_path = self.root / "ocr_results.jsonl"

        self.source_path = "race_09.jpeg"
        self.image_id = image_id_from_relative_path(self.source_path)

        detections = (
            Detection(
                label_id=3,
                label="motorbike",
                score=0.90,
                box=(0, 0, 80, 60),
            ),
            Detection(
                label_id=0,
                label="person",
                score=0.85,
                box=(0, 0, 40, 80),
            ),
        )

        record = ImageDetectionRecord(
            image_id=self.image_id,
            source_path=self.source_path,
            model_id="test-detector",
            confidence_threshold=0.30,
            detections=detections,
            image_width=100,
            image_height=100,
            exif_orientation=1,
            status="ok",
            error=None,
        )

        detection_config = ManifestConfig(
            model_id="test-detector",
            confidence_threshold=0.30,
        )

        detection_manifest = DetectionManifest(
            self.detection_path,
            detection_config,
        )
        detection_manifest.append(record)

        self.crop_dir = self.crop_root / self.image_id
        self.crop_dir.mkdir()

        self.crop_path = (
            self.crop_dir
            / f"{self.image_id}_det-0000_motorbike.jpg"
        )

        Image.new("RGB", (100, 80), "white").save(self.crop_path)

        self.config = OCRManifestConfig(
            engine_id="test-engine",
            languages=("en",),
            min_confidence=0.20,
        )

    def run_batch(self, recognizer):
        return run_ocr_batch(
            crop_root=self.crop_root,
            detection_manifest_path=self.detection_path,
            ocr_manifest_path=self.ocr_path,
            recognizer=recognizer,
            config=self.config,
        )

    def test_processes_motorbike_crop(self):
        recognizer = FakeRecognizer()
        summary = self.run_batch(recognizer)

        self.assertEqual(summary.discovered_crops, 1)
        self.assertEqual(summary.processed_successfully, 1)
        self.assertEqual(summary.failed, 0)
        self.assertEqual(summary.candidates_found, 1)

        manifest = OCRManifest(self.ocr_path, self.config)
        result = manifest.records[0]

        self.assertEqual(result.source_path, self.source_path)
        self.assertEqual(result.detection_index, 0)
        self.assertEqual(result.candidates[0].number, "46")

    def test_skips_previously_successful_crop(self):
        recognizer = FakeRecognizer()

        self.run_batch(recognizer)
        summary = self.run_batch(recognizer)

        self.assertEqual(summary.skipped_completed, 1)
        self.assertEqual(summary.processed_successfully, 0)
        self.assertEqual(recognizer.calls, 1)

    def test_failed_crop_can_be_retried(self):
        recognizer = FakeRecognizer(fail_count=1)

        first = self.run_batch(recognizer)
        self.assertEqual(first.failed, 1)

        second = self.run_batch(recognizer)
        self.assertEqual(second.processed_successfully, 1)

        manifest = OCRManifest(self.ocr_path, self.config)

        self.assertEqual(len(manifest.records), 2)
        self.assertEqual(manifest.records[-1].status, "ok")

    def test_detection_manifest_is_never_modified(self):
        before = self.detection_path.read_bytes()

        self.run_batch(FakeRecognizer())

        after = self.detection_path.read_bytes()
        self.assertEqual(before, after)

    def test_rejects_crop_with_wrong_detection_index(self):
        self.crop_path.unlink()

        invalid_path = (
            self.crop_dir
            / f"{self.image_id}_det-0001_motorbike.jpg"
        )
        Image.new("RGB", (100, 80), "white").save(invalid_path)

        with self.assertRaises(ValueError):
            self.run_batch(FakeRecognizer())

    def test_rejects_confidence_configuration_mismatch(self):
        recognizer = FakeRecognizer()
        recognizer.min_confidence = 0.50

        with self.assertRaises(ValueError):
            self.run_batch(recognizer)

    def test_empty_crop_directory(self):
        self.crop_path.unlink()

        summary = self.run_batch(FakeRecognizer())

        self.assertEqual(summary.discovered_crops, 0)
        self.assertEqual(summary.attempted, 0)

    def test_unreadable_crop_is_recorded_as_failure(self):
        self.crop_path.write_bytes(b"not a valid image")

        summary = self.run_batch(FakeRecognizer())

        self.assertEqual(summary.failed, 1)

        manifest = OCRManifest(self.ocr_path, self.config)
        self.assertEqual(manifest.records[0].status, "error")


if __name__ == "__main__":
    unittest.main()
