
"""Tests for pairwise cosine similarity."""

import unittest

import numpy as np

from src.clustering.similarity import cosine_similarity_matrix


class CosineSimilarityTests(unittest.TestCase):

    def setUp(self):
        self.vectors = np.asarray(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
            ],
            dtype=np.float32,
        )
        self.vectors[2] /= np.linalg.norm(self.vectors[2])

    def test_returns_square_similarity_matrix(self):
        result = cosine_similarity_matrix(self.vectors)

        self.assertEqual(result.shape, (3, 3))

    def test_diagonal_is_one(self):
        result = cosine_similarity_matrix(self.vectors)

        np.testing.assert_allclose(np.diag(result), 1.0)

    def test_matrix_is_symmetric(self):
        result = cosine_similarity_matrix(self.vectors)

        np.testing.assert_allclose(result, result.T)

    def test_orthogonal_vectors_have_zero_similarity(self):
        result = cosine_similarity_matrix(self.vectors)

        self.assertAlmostEqual(float(result[0, 1]), 0.0, places=6)

    def test_identical_vectors_have_unit_similarity(self):
        vectors = np.asarray([[1.0, 0.0], [1.0, 0.0]])
        result = cosine_similarity_matrix(vectors)

        self.assertAlmostEqual(float(result[0, 1]), 1.0, places=6)

    def test_empty_input(self):
        result = cosine_similarity_matrix(
            np.empty((0, 384), dtype=np.float32)
        )

        self.assertEqual(result.shape, (0, 0))

    def test_rejects_non_normalized_vectors(self):
        with self.assertRaises(ValueError):
            cosine_similarity_matrix(
                np.asarray([[2.0, 0.0]], dtype=np.float32)
            )

    def test_rejects_zero_vectors(self):
        with self.assertRaises(ValueError):
            cosine_similarity_matrix(
                np.asarray([[0.0, 0.0]], dtype=np.float32)
            )

    def test_rejects_non_finite_values(self):
        with self.assertRaises(ValueError):
            cosine_similarity_matrix(
                np.asarray([[np.nan, 0.0]], dtype=np.float32)
            )

    def test_rejects_one_dimensional_input(self):
        with self.assertRaises(ValueError):
            cosine_similarity_matrix(
                np.asarray([1.0, 0.0], dtype=np.float32)
            )

    def test_returns_float32(self):
        result = cosine_similarity_matrix(self.vectors)

        self.assertEqual(result.dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
