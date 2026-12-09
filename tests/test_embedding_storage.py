"""Tests for append-only embedding storage."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.embeddings import (
    DuplicateCropError,
    EmbeddingStore,
    EmbeddingStoreError,
    InvalidEmbeddingError,
)


def unit_vector(dimension=4):
    vector = np.zeros(dimension, dtype=np.float32)
    vector[0] = 1.0
    return vector


class EmbeddingStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name) / "embedding_store"
        self.store = EmbeddingStore(self.root, embedding_dimension=4)

    def append_one(self, crop_id="crop-001", label="motorbike", vector=None):
        return self.store.append(
            crop_id=crop_id,
            image_id="image-abc",
            crop_filename=f"{crop_id}_{label}.jpg",
            label=label,
            model_id="facebook/dinov2-small",
            embedding=unit_vector() if vector is None else vector,
        )

    def test_initialize_creates_store_files(self):
        self.store.initialize()
        self.assertTrue((self.root / "vectors").is_dir())
        self.assertTrue((self.root / "metadata.jsonl").is_file())

    def test_append_stores_person_and_motorbike_labels(self):
        self.append_one("crop-person", "person")
        self.append_one("crop-bike", "motorbike")
        records = self.store.records()
        self.assertEqual([r.label for r in records], ["person", "motorbike"])

    def test_append_persists_vector_and_metadata(self):
        record = self.append_one()
        self.assertTrue((self.root / record.vector_file).is_file())
        self.assertEqual(len(self.store.records()), 1)

    def test_load_vector_round_trips_values(self):
        vector = unit_vector()
        record = self.append_one(vector=vector)
        np.testing.assert_array_equal(self.store.load_vector(record), vector)

    def test_load_all_preserves_record_vector_order(self):
        first = unit_vector()
        second = np.zeros(4, dtype=np.float32)
        second[1] = 1.0
        self.append_one("one", vector=first)
        self.append_one("two", vector=second)
        records, matrix = self.store.load_all()
        self.assertEqual([r.crop_id for r in records], ["one", "two"])
        np.testing.assert_array_equal(matrix, np.stack([first, second]))

    def test_empty_load_all_returns_correct_shape(self):
        records, matrix = self.store.load_all()
        self.assertEqual(records, ())
        self.assertEqual(matrix.shape, (0, 4))
        self.assertEqual(matrix.dtype, np.float32)

    def test_duplicate_crop_id_is_rejected(self):
        self.append_one()
        with self.assertRaises(DuplicateCropError):
            self.append_one()

    def test_non_normalized_vector_is_rejected(self):
        with self.assertRaises(InvalidEmbeddingError):
            self.append_one(vector=np.array([2, 0, 0, 0], dtype=np.float32))

    def test_wrong_dimension_is_rejected(self):
        with self.assertRaises(InvalidEmbeddingError):
            self.append_one(vector=np.array([1, 0], dtype=np.float32))

    def test_non_finite_vector_is_rejected(self):
        with self.assertRaises(InvalidEmbeddingError):
            self.append_one(vector=np.array([np.nan, 0, 0, 0], dtype=np.float32))

    def test_unknown_label_is_rejected(self):
        with self.assertRaises(ValueError):
            self.append_one(label="car")

    def test_invalid_crop_id_is_rejected(self):
        with self.assertRaises(ValueError):
            self.append_one(crop_id="../escape")

    def test_empty_metadata_fields_are_rejected(self):
        with self.assertRaises(ValueError):
            self.store.append(
                crop_id="x",
                image_id=" ",
                crop_filename="x.jpg",
                label="person",
                model_id="model",
                embedding=unit_vector(),
            )

    def test_truncated_final_line_is_recovered(self):
        self.append_one("first")
        with (self.root / "metadata.jsonl").open("ab") as stream:
            stream.write(b'{"crop_id":"partial"')
        records = self.store.records()
        self.assertEqual([r.crop_id for r in records], ["first"])
        self.assertTrue((self.root / "metadata.jsonl").read_bytes().endswith(b"\n"))

    def test_unterminated_tail_can_be_rejected(self):
        self.append_one("first")
        with (self.root / "metadata.jsonl").open("ab") as stream:
            stream.write(b'{"crop_id":"partial"')
        with self.assertRaises(EmbeddingStoreError):
            self.store.records(recover_truncated_tail=False)

    def test_orphan_vector_is_ignored_and_can_be_replaced_on_retry(self):
        self.store.initialize()
        orphan = self.root / "vectors" / "retry.npy"
        np.save(orphan, np.array([0, 1, 0, 0], dtype=np.float32))
        record = self.append_one("retry")
        self.assertEqual(len(self.store.records()), 1)
        np.testing.assert_array_equal(self.store.load_vector(record), unit_vector())

    def test_metadata_is_jsonl(self):
        self.append_one()
        payload = json.loads((self.root / "metadata.jsonl").read_text().strip())
        self.assertEqual(payload["embedding_dimension"], 4)
        self.assertEqual(payload["model_id"], "facebook/dinov2-small")

    def test_records_are_immutable(self):
        record = self.append_one()
        with self.assertRaises(Exception):
            record.label = "person"


if __name__ == "__main__":
    unittest.main()
