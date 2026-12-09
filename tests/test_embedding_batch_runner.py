"""Tests for resumable batch embedding extraction."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.embeddings import EmbeddingStore, run_embedding_batch


class FakeEmbedder:
    model_id = "test/fake-dinov2"

    def __init__(self):
        self.calls = 0

    def embed(self, image):
        self.calls += 1
        vector = np.zeros(384, dtype=np.float32)
        vector[0] = 1.0
        return tuple(float(x) for x in vector)


class EmbeddingBatchRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.crop_dir = self.root / "crops"
        self.crop_dir.mkdir()
        self.store = EmbeddingStore(self.root / "store")
        self.embedder = FakeEmbedder()

    def make_crop(self, name, size=(80, 50), color=(120, 80, 40)):
        path = self.crop_dir / name
        Image.new("RGB", size, color).save(path)
        return path

    def test_processes_person_and_motorbike_crops(self):
        self.make_crop("abc123_det-0000_motorbike.jpg")
        self.make_crop("abc123_det-0001_person.jpg")
        summary = run_embedding_batch(
            crop_dir=self.crop_dir, store=self.store, embedder=self.embedder
        )
        self.assertEqual(summary.embedded, 2)
        self.assertEqual(
            [record.label for record in self.store.records()],
            ["motorbike", "person"],
        )

    def test_non_target_label_is_skipped_not_failed(self):
        self.make_crop("abc123_det-0000_backpack.jpg")
        summary = run_embedding_batch(
            crop_dir=self.crop_dir, store=self.store, embedder=self.embedder
        )
        self.assertEqual(summary.discovered, 1)
        self.assertEqual(summary.embedded, 0)
        self.assertEqual(summary.skipped_non_target_label, 1)
        self.assertEqual(summary.failed, 0)
        self.assertEqual(self.embedder.calls, 0)
        self.assertEqual(self.store.records(), ())

    def test_mixed_targets_and_non_targets_are_accounted_for(self):
        self.make_crop("abc123_det-0000_motorbike.jpg")
        self.make_crop("abc123_det-0001_person.jpg")
        self.make_crop("abc123_det-0002_backpack.jpg")
        summary = run_embedding_batch(
            crop_dir=self.crop_dir, store=self.store, embedder=self.embedder
        )
        self.assertEqual(summary.discovered, 3)
        self.assertEqual(summary.embedded, 2)
        self.assertEqual(summary.skipped_non_target_label, 1)
        self.assertEqual(summary.failed, 0)

    def test_resume_skips_existing_crop(self):
        self.make_crop("abc123_det-0000_motorbike.jpg")
        first = run_embedding_batch(
            crop_dir=self.crop_dir, store=self.store, embedder=self.embedder
        )
        second = run_embedding_batch(
            crop_dir=self.crop_dir, store=self.store, embedder=self.embedder
        )
        self.assertEqual(first.embedded, 1)
        self.assertEqual(second.skipped_existing, 1)
        self.assertEqual(second.embedded, 0)
        self.assertEqual(self.embedder.calls, 1)

    def test_metadata_retains_image_id_and_crop_filename(self):
        path = self.make_crop("sourcehash_det-0007_person.jpg")
        run_embedding_batch(
            crop_dir=self.crop_dir, store=self.store, embedder=self.embedder
        )
        record = self.store.records()[0]
        self.assertEqual(record.image_id, "sourcehash")
        self.assertEqual(record.crop_filename, path.name)

    def test_unsupported_files_are_counted(self):
        self.make_crop("abc_det-0000_person.jpg")
        (self.crop_dir / "notes.txt").write_text("not an image")
        summary = run_embedding_batch(
            crop_dir=self.crop_dir, store=self.store, embedder=self.embedder
        )
        self.assertEqual(summary.unsupported_files, 1)
        self.assertEqual(summary.embedded, 1)

    def test_corrupt_image_is_reported_without_stopping_batch(self):
        (self.crop_dir / "abc_det-0000_person.jpg").write_bytes(b"broken")
        self.make_crop("def_det-0001_motorbike.jpg")
        summary = run_embedding_batch(
            crop_dir=self.crop_dir, store=self.store, embedder=self.embedder
        )
        self.assertEqual(summary.failed, 1)
        self.assertEqual(summary.embedded, 1)
        self.assertEqual(len(summary.errors), 1)

    def test_malformed_crop_filename_is_reported(self):
        self.make_crop("not_a_production_crop.jpg")
        summary = run_embedding_batch(
            crop_dir=self.crop_dir, store=self.store, embedder=self.embedder
        )
        self.assertEqual(summary.failed, 1)
        self.assertIn("crop filename", summary.errors[0].error)

    def test_non_recursive_mode_only_processes_top_level(self):
        nested = self.crop_dir / "nested"
        nested.mkdir()
        Image.new("RGB", (30, 20)).save(nested / "abc_det-0000_person.jpg")
        summary = run_embedding_batch(
            crop_dir=self.crop_dir,
            store=self.store,
            embedder=self.embedder,
            recursive=False,
        )
        self.assertEqual(summary.discovered, 0)
        self.assertEqual(summary.embedded, 0)

    def test_recursive_mode_processes_nested_crops(self):
        nested = self.crop_dir / "nested"
        nested.mkdir()
        Image.new("RGB", (30, 20)).save(nested / "abc_det-0000_person.jpg")
        summary = run_embedding_batch(
            crop_dir=self.crop_dir, store=self.store, embedder=self.embedder
        )
        self.assertEqual(summary.embedded, 1)

    def test_missing_directory_is_rejected(self):
        with self.assertRaises(FileNotFoundError):
            run_embedding_batch(
                crop_dir=self.root / "missing",
                store=self.store,
                embedder=self.embedder,
            )

    def test_invalid_embedder_is_rejected(self):
        with self.assertRaises(ValueError):
            run_embedding_batch(
                crop_dir=self.crop_dir,
                store=self.store,
                embedder=object(),
            )

    def test_summary_to_dict_includes_non_target_count(self):
        self.make_crop("abc_det-0000_backpack.jpg")
        summary = run_embedding_batch(
            crop_dir=self.crop_dir, store=self.store, embedder=self.embedder
        )
        self.assertEqual(
            summary.to_dict(),
            {
                "discovered": 1,
                "embedded": 0,
                "skipped_existing": 0,
                "skipped_non_target_label": 1,
                "failed": 0,
                "unsupported_files": 0,
            },
        )


if __name__ == "__main__":
    unittest.main()
