"""Tests for FAISS cosine-similarity indexing and retrieval."""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.embeddings import EmbeddingRecord, FaissEmbeddingIndex


def record(crop_id, label, model_id="facebook/dinov2-small"):
    return EmbeddingRecord(
        crop_id=crop_id,
        image_id=f"image-{crop_id}",
        crop_filename=f"{crop_id}_{label}.jpg",
        label=label,
        model_id=model_id,
        embedding_dimension=4,
        vector_file=f"vectors/{crop_id}.npy",
        l2_norm=1.0,
    )


def sample_data():
    diagonal = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32) / math.sqrt(2)
    records = [
        record("p1", "person"),
        record("p2", "person"),
        record("m1", "motorbike"),
        record("m2", "motorbike"),
    ]
    vectors = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            diagonal,
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    return records, vectors


class FaissEmbeddingIndexTests(unittest.TestCase):
    def setUp(self):
        self.records, self.vectors = sample_data()
        self.index = FaissEmbeddingIndex(4).build(self.records, self.vectors)

    def test_build_creates_separate_category_indexes(self):
        self.assertEqual(self.index._indexes["person"].ntotal, 2)
        self.assertEqual(self.index._indexes["motorbike"].ntotal, 2)

    def test_model_id_is_preserved(self):
        self.assertEqual(self.index.model_id, "facebook/dinov2-small")

    def test_global_search_returns_descending_cosine_scores(self):
        results = self.index.search(self.vectors[0], top_k=4)
        self.assertEqual([r.record.crop_id for r in results[:2]], ["p1", "m1"])
        scores = [r.score for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertAlmostEqual(results[0].score, 1.0, places=6)
        self.assertAlmostEqual(results[1].score, 1 / math.sqrt(2), places=6)

    def test_label_filter_returns_only_person(self):
        results = self.index.search(self.vectors[0], top_k=5, label="person")
        self.assertTrue(results)
        self.assertTrue(all(r.record.label == "person" for r in results))

    def test_label_filter_returns_only_motorbike(self):
        results = self.index.search(self.vectors[0], top_k=5, label="motorbike")
        self.assertTrue(results)
        self.assertTrue(all(r.record.label == "motorbike" for r in results))

    def test_top_k_is_respected(self):
        self.assertEqual(len(self.index.search(self.vectors[0], top_k=1)), 1)

    def test_top_k_larger_than_index_returns_available_results(self):
        self.assertEqual(len(self.index.search(self.vectors[0], top_k=20)), 4)

    def test_search_with_no_indexed_category_returns_empty(self):
        empty_index = FaissEmbeddingIndex(4).build([], np.empty((0, 4), dtype=np.float32))
        self.assertEqual(empty_index.search(self.vectors[0]), ())

    def test_rejects_non_positive_top_k(self):
        with self.assertRaises(ValueError):
            self.index.search(self.vectors[0], top_k=0)

    def test_rejects_non_integer_top_k(self):
        with self.assertRaises(TypeError):
            self.index.search(self.vectors[0], top_k=1.5)

    def test_rejects_invalid_label(self):
        with self.assertRaises(ValueError):
            self.index.search(self.vectors[0], label="backpack")

    def test_rejects_wrong_query_dimension(self):
        with self.assertRaises(ValueError):
            self.index.search([1.0, 0.0], top_k=2)

    def test_rejects_non_normalized_query(self):
        with self.assertRaises(ValueError):
            self.index.search([2.0, 0.0, 0.0, 0.0])

    def test_rejects_non_finite_query(self):
        with self.assertRaises(ValueError):
            self.index.search([float("nan"), 0.0, 0.0, 0.0])

    def test_rejects_wrong_vector_matrix_shape(self):
        with self.assertRaises(ValueError):
            FaissEmbeddingIndex(4).build(self.records, np.zeros((4, 3)))

    def test_rejects_non_normalized_index_vectors(self):
        invalid = self.vectors.copy()
        invalid[0] *= 2
        with self.assertRaises(ValueError):
            FaissEmbeddingIndex(4).build(self.records, invalid)

    def test_rejects_duplicate_crop_ids(self):
        duplicate_records = [self.records[0], self.records[0]]
        duplicate_vectors = self.vectors[:2]
        with self.assertRaises(ValueError):
            FaissEmbeddingIndex(4).build(duplicate_records, duplicate_vectors)

    def test_rejects_mixed_model_ids(self):
        mixed = list(self.records)
        mixed[0] = record("p1", "person", model_id="different-model")
        with self.assertRaises(ValueError):
            FaissEmbeddingIndex(4).build(mixed, self.vectors)

    def test_rejects_unknown_record_label(self):
        invalid = list(self.records)
        invalid[0] = record("p1", "backpack")
        with self.assertRaises(ValueError):
            FaissEmbeddingIndex(4).build(invalid, self.vectors)

    def test_save_and_load_preserve_search_results(self):
        with tempfile.TemporaryDirectory() as temp:
            self.index.save(temp)
            loaded = FaissEmbeddingIndex.load(temp)
            before = self.index.search(self.vectors[0], top_k=4)
            after = loaded.search(self.vectors[0], top_k=4)
            self.assertEqual(
                [(x.record.crop_id, x.record.label) for x in before],
                [(x.record.crop_id, x.record.label) for x in after],
            )
            np.testing.assert_allclose(
                [x.score for x in before],
                [x.score for x in after],
                rtol=1e-6,
                atol=1e-6,
            )

    def test_load_rejects_missing_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):
                FaissEmbeddingIndex.load(temp)

    def test_from_store_uses_store_embeddings(self):
        from src.embeddings import EmbeddingStore

        with tempfile.TemporaryDirectory() as temp:
            store = EmbeddingStore(Path(temp) / "store", embedding_dimension=4)
            for rec, vector in zip(self.records, self.vectors):
                store.append(
                    crop_id=rec.crop_id,
                    image_id=rec.image_id,
                    crop_filename=rec.crop_filename,
                    label=rec.label,
                    model_id=rec.model_id,
                    embedding=vector,
                )
            index = FaissEmbeddingIndex.from_store(store)
            self.assertEqual(index._indexes["person"].ntotal, 2)
            self.assertEqual(index._indexes["motorbike"].ntotal, 2)


if __name__ == "__main__":
    unittest.main()
