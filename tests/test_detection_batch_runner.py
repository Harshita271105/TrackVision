"""Tests for the sequential resumable detection batch runner."""

from logging import root
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.detection.batch_runner import run_batch
from src.detection.manifest import read_manifest
from src.detection.schemas import Detection


class FakeDetector:
    model_id = "test/fake-detector"
    confidence_threshold = 0.3

    def __init__(self, fail_first_call=False):
        self.fail_first_call = fail_first_call
        self.calls = 0

    def detect(self, image):
        self.calls += 1

        if self.fail_first_call and self.calls == 1:
            raise RuntimeError("simulated inference failure")

        return (
            Detection(
                label_id=3,
                label="motorbike",
                score=0.9,
                box=(5, 5, min(25, image.width), min(25, image.height)),
            ),
        )
    
class BatchRunnerTests(unittest.TestCase):
    def _make_image(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (40, 30), "white").save(path)

    def test_processes_images_writes_manifest_and_crops(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "images"
            self._make_image(root / "a.jpg")
            self._make_image(root / "nested" / "b.png")
            detector = FakeDetector()

            summary = run_batch(
                root,
                Path(temp) / "results.jsonl",
                Path(temp) / "crops",
                detector,
            )

            self.assertEqual(summary.discovered_valid_images, 2)
            self.assertEqual(summary.processed_successfully, 2)
            self.assertEqual(summary.failed, 0)
            self.assertEqual(summary.crops_saved, 2)
            self.assertEqual(detector.calls, 2)
            self.assertEqual(len(list((Path(temp) / "crops").rglob("*.jpg"))), 2)

            snapshot = read_manifest(Path(temp) / "results.jsonl")
            self.assertEqual(len(snapshot.records), 2)
            self.assertEqual(snapshot.completed_image_ids, frozenset(
                record.image_id for record in snapshot.records
            ))

    def test_second_run_skips_successful_images(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "images"
            self._make_image(root / "a.jpg")
            manifest = Path(temp) / "results.jsonl"
            detector = FakeDetector()

            first = run_batch(root, manifest, Path(temp) / "crops", detector)
            second = run_batch(root, manifest, Path(temp) / "crops", detector)

            self.assertEqual(first.processed_successfully, 1)
            self.assertEqual(second.processed_successfully, 0)
            self.assertEqual(second.skipped_completed, 1)
            self.assertEqual(detector.calls, 1)
            self.assertEqual(len(read_manifest(manifest).records), 1)

    def test_unsupported_files_are_counted_not_processed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "images"
            root.mkdir()
            (root / "notes.txt").write_text("not an image", encoding="utf-8")
            detector = FakeDetector()

            summary = run_batch(
                root, Path(temp) / "results.jsonl", Path(temp) / "crops", detector
            )

            self.assertEqual(summary.unsupported_files, 1)
            self.assertEqual(summary.discovered_valid_images, 0)
            self.assertEqual(detector.calls, 0)

    def test_loader_failure_is_recorded_as_retryable_error(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "images"
            root.mkdir()
            (root / "broken.jpg").write_bytes(b"not a real jpeg")
            manifest = Path(temp) / "results.jsonl"

            summary = run_batch(
                root, manifest, Path(temp) / "crops", FakeDetector()
            )

            self.assertEqual(summary.failed, 1)
            self.assertEqual(summary.loader_failures, 1)
            snapshot = read_manifest(manifest)
            self.assertEqual(len(snapshot.records), 1)
            self.assertEqual(snapshot.records[0].status, "error")

    def test_inference_failure_is_recorded_without_detections(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "images"
            root.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (40, 30), (255, 0, 0)).save(root / "a.jpg")
            manifest = Path(temp) / "results.jsonl"
            detector = FakeDetector(fail_first_call=True)

            summary = run_batch(root, manifest, Path(temp) / "crops", detector)

            self.assertEqual(summary.failed, 1)
            record = read_manifest(manifest).records[0]
            self.assertEqual(record.status, "error")
            self.assertEqual(record.detections, ())
            self.assertIn("simulated inference failure", record.error)

    def test_failed_images_are_retried_on_next_run(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "images"
            root.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (40, 30), (255, 0, 0)).save(root / "a.jpg")
            manifest = Path(temp) / "results.jsonl"
            failing = FakeDetector(fail_first_call=True)

            first = run_batch(root, manifest, Path(temp) / "crops", failing)
            second = run_batch(root, manifest, Path(temp) / "crops", FakeDetector())
            
            self.assertEqual(first.failed, 1)
            self.assertEqual(second.processed_successfully, 1)
            snapshot = read_manifest(manifest)
            self.assertEqual(len(snapshot.records), 2)
            self.assertEqual(snapshot.records[-1].status, "ok")

    def test_rejects_missing_input_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):
                run_batch(
                    Path(temp) / "missing",
                    Path(temp) / "results.jsonl",
                    Path(temp) / "crops",
                    FakeDetector(),
                )


if __name__ == "__main__":
    unittest.main()
