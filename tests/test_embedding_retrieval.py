"""Tests for image-to-image retrieval."""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.embeddings import (
    EmbeddingRecord,
    FaissEmbeddingIndex,
    ImageRetriever,
)


def make_record(crop_id, label):
    return EmbeddingRecord(
        crop_id=crop_id,
        image_id=f"image-{crop_id}",
        crop_filename=f"{crop_id}_{label}.jpg",
        label=label,
        model_id="test/model",
        embedding_dimension=4,
        vector_file=f"vectors/{crop_id}.npy",
        l2_norm=1.0,
    )


def build_index():
    root2 = math.sqrt(2.0)
    records = [
        make_record("query-bike", "motorbike"),
        make_record("other-bike", "motorbike"),
        make_record("person-a", "person"),
        make_record("person-b", "person"),
    ]
    vectors = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.9, 0.1, 0.0, 0.0],
            [1.0 / root2, 0.0, 1.0 / root2, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return FaissEmbeddingIndex(4).build(records, vectors)


class FakeEmbedder:
    model_id = "test/model"

    def __init__(self, vector):
        self.vector = tuple(float(x) for x in vector)
        self.calls = 0

    def embed(self, image):
        self.calls += 1
        self.last_image_size = image.size
        return self.vector


class ImageRetrieverTests(unittest.TestCase):
    def setUp(self):
        self.index = build_index()
        self.embedder = FakeEmbedder([1.0, 0.0, 0.0, 0.0])
        self.retriever = ImageRetriever(self.embedder, self.index)

    def test_same_category_search_filters_to_motorbike(self):
        image = Image.new("RGB", (100, 60), (80, 100, 120))
        response = self.retriever.search_image(
            image, query_label="motorbike", top_k=5
        )
        self.assertEqual(response.search_scope, "same_category")
        self.assertTrue(response.matches)
        self.assertTrue(all(r.record.label == "motorbike" for r in response.matches))

    def test_cross_category_search_returns_both_labels(self):
        image = Image.new("RGB", (100, 60), (80, 100, 120))
        response = self.retriever.search_image(
            image, search_scope="all_categories", top_k=5
        )
        labels = {result.record.label for result in response.matches}
        self.assertEqual(labels, {"person", "motorbike"})

    def test_same_category_is_default_for_pil_image(self):
        image = Image.new("RGB", (100, 60))
        with self.assertRaises(ValueError):
            self.retriever.search_image(image)

    def test_cross_category_does_not_require_query_label(self):
        image = Image.new("RGB", (100, 60))
        response = self.retriever.search_image(
            image, search_scope="all_categories"
        )
        self.assertEqual(response.search_scope, "all_categories")

    def test_search_crop_infers_label_and_excludes_query(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "abc123_det-0000_motorbike.jpg"
            Image.new("RGB", (80, 50), (20, 30, 40)).save(path)
            response = self.retriever.search_crop(path, top_k=5)
        self.assertEqual(response.query_crop_id, path.stem)
        self.assertEqual(response.query_label, "motorbike")
        self.assertTrue(all(r.record.crop_id != path.stem for r in response.matches))
        self.assertTrue(all(r.record.label == "motorbike" for r in response.matches))

    def test_search_crop_can_search_across_categories(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "abc123_det-0000_motorbike.jpg"
            Image.new("RGB", (80, 50)).save(path)
            response = self.retriever.search_crop(
                path, search_scope="all_categories", top_k=5
            )
        self.assertEqual(
            {r.record.label for r in response.matches},
            {"person", "motorbike"},
        )
        self.assertTrue(all(r.record.crop_id != path.stem for r in response.matches))

    def test_search_crop_backpack_only_supports_cross_category_mode(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "abc123_det-0000_backpack.jpg"
            Image.new("RGB", (80, 50)).save(path)
            with self.assertRaises(ValueError):
                self.retriever.search_crop(path)

    def test_search_crop_backpack_can_query_all_categories(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "abc123_det-0000_backpack.jpg"
            Image.new("RGB", (80, 50)).save(path)
            response = self.retriever.search_crop(
                path, search_scope="all_categories"
            )
        self.assertEqual(response.query_label, None)

    def test_non_positive_top_k_is_rejected_even_when_excluding_query(self):
        image = Image.new("RGB", (50, 50))
        with self.assertRaises(ValueError):
            self.retriever.search_image(
                image,
                query_label="person",
                top_k=0,
                exclude_crop_id="query-id",
            )

    def test_non_integer_top_k_is_rejected(self):
        image = Image.new("RGB", (50, 50))
        with self.assertRaises(TypeError):
            self.retriever.search_image(
                image, query_label="person", top_k=1.5
            )

    def test_invalid_scope_is_rejected(self):
        image = Image.new("RGB", (50, 50))
        with self.assertRaises(ValueError):
            self.retriever.search_image(
                image, query_label="person", search_scope="everything"
            )

    def test_invalid_query_label_is_rejected(self):
        image = Image.new("RGB", (50, 50))
        with self.assertRaises(ValueError):
            self.retriever.search_image(image, query_label="backpack")

    def test_non_image_input_is_rejected(self):
        with self.assertRaises(TypeError):
            self.retriever.search_image("not an image", query_label="person")

    def test_missing_query_crop_is_rejected(self):
        with self.assertRaises(FileNotFoundError):
            self.retriever.search_crop("missing_det-0000_person.jpg")

    def test_invalid_crop_filename_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "not-a-trackvision-crop.jpg"
            Image.new("RGB", (40, 40)).save(path)
            with self.assertRaises(ValueError):
                self.retriever.search_crop(path)

    def test_embedder_must_match_index_model(self):
        class OtherEmbedder(FakeEmbedder):
            model_id = "different/model"
        with self.assertRaises(ValueError):
            ImageRetriever(OtherEmbedder([1, 0, 0, 0]), self.index)

    def test_preprocessed_image_is_224_square(self):
        image = Image.new("RGB", (120, 60))
        self.retriever.search_image(
            image, query_label="person", top_k=1
        )
        self.assertEqual(self.embedder.last_image_size, (224, 224))


if __name__ == "__main__":
    unittest.main()
