
"""Tests for experimental motorbike complete-linkage clustering."""

import unittest

import numpy as np

from src.clustering import cluster_motorbikes
from src.embeddings.storage import EmbeddingRecord


def make_record(crop_id, label="motorbike", image_id=None):
    return EmbeddingRecord(
        crop_id=crop_id,
        image_id=(
            image_id if image_id is not None
            else "image-" + crop_id
        ),
        crop_filename=crop_id + "_motorbike.jpg",
        label=label,
        model_id="facebook/dinov2-small",
        embedding_dimension=2,
        vector_file="vectors/" + crop_id + ".npy",
        l2_norm=1.0,
    )


class BikeClusteringTests(unittest.TestCase):

    def test_groups_identical_motorbike_vectors(self):
        records = [make_record("bike-a"), make_record("bike-b")]
        vectors = np.asarray([[1, 0], [1, 0]], dtype=np.float32)

        result = cluster_motorbikes(
            records, vectors, similarity_threshold=0.90
        )

        self.assertEqual(len(result.clusters), 1)
        self.assertEqual(result.clustered_count, 2)
        self.assertEqual(result.unassigned_count, 0)

    def test_keeps_orthogonal_bikes_unassigned(self):
        records = [make_record("bike-a"), make_record("bike-b")]
        vectors = np.asarray([[1, 0], [0, 1]], dtype=np.float32)

        result = cluster_motorbikes(
            records, vectors, similarity_threshold=0.80
        )

        self.assertEqual(len(result.clusters), 0)
        self.assertEqual(result.unassigned_count, 2)

    def test_complete_link_prevents_similarity_chaining(self):
        # Adjacent pairs have cosine similarity about 0.866.
        # The first and third vectors have similarity 0.5.
        angles = np.deg2rad([0, 30, 60])
        vectors = np.column_stack(
            [np.cos(angles), np.sin(angles)]
        ).astype(np.float32)

        records = [
            make_record("bike-a"),
            make_record("bike-b"),
            make_record("bike-c"),
        ]

        result = cluster_motorbikes(
            records, vectors, similarity_threshold=0.80
        )

        self.assertEqual(len(result.clusters), 1)
        self.assertEqual(len(result.clusters[0].members), 2)
        self.assertEqual(result.unassigned_count, 1)

    def test_ignores_person_embeddings(self):
        records = [
            make_record("bike-a"),
            make_record("person-a", label="person"),
            make_record("bike-b"),
        ]
        vectors = np.asarray(
            [[1, 0], [0, 1], [1, 0]],
            dtype=np.float32,
        )

        result = cluster_motorbikes(
            records, vectors, similarity_threshold=0.90
        )

        self.assertEqual(result.clustered_count, 2)
        self.assertEqual(result.unassigned_count, 0)

    def test_cluster_members_meet_complete_link_threshold(self):
        records = [
            make_record("bike-a"),
            make_record("bike-b"),
            make_record("bike-c"),
        ]
        vectors = np.asarray(
            [[1, 0], [0.99, 0.1], [0.98, 0.2]],
            dtype=np.float32,
        )
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

        result = cluster_motorbikes(
            records, vectors, similarity_threshold=0.95
        )

        for cluster in result.clusters:
            self.assertGreaterEqual(
                cluster.minimum_pairwise_similarity, 0.95
            )

    def test_cluster_id_is_deterministic(self):
        records = [make_record("bike-b"), make_record("bike-a")]
        vectors = np.asarray([[1, 0], [1, 0]], dtype=np.float32)

        first = cluster_motorbikes(records, vectors)
        second = cluster_motorbikes(records, vectors)

        self.assertEqual(
            first.clusters[0].cluster_id,
            second.clusters[0].cluster_id,
        )

    def test_minimum_cluster_size_keeps_small_group_unassigned(self):
        records = [make_record("bike-a"), make_record("bike-b")]
        vectors = np.asarray([[1, 0], [1, 0]], dtype=np.float32)

        result = cluster_motorbikes(
            records, vectors, min_cluster_size=3
        )

        self.assertEqual(result.clustered_count, 0)
        self.assertEqual(result.unassigned_count, 2)

    def test_empty_input(self):
        result = cluster_motorbikes(
            [], np.empty((0, 2), dtype=np.float32)
        )

        self.assertEqual(result.clusters, ())
        self.assertEqual(result.unassigned, ())

    def test_rejects_mismatched_vector_rows(self):
        records = [make_record("bike-a")]

        with self.assertRaises(ValueError):
            cluster_motorbikes(
                records, np.empty((0, 2), dtype=np.float32)
            )

    def test_rejects_non_normalized_vectors(self):
        records = [make_record("bike-a")]
        vectors = np.asarray([[2, 0]], dtype=np.float32)

        with self.assertRaises(ValueError):
            cluster_motorbikes(records, vectors)

    def test_rejects_duplicate_motorbike_crop_ids(self):
        records = [make_record("bike-a"), make_record("bike-a")]
        vectors = np.asarray([[1, 0], [1, 0]], dtype=np.float32)

        with self.assertRaises(ValueError):
            cluster_motorbikes(records, vectors)

        def test_rejects_invalid_threshold(self):
            with self.assertRaises(ValueError):
                cluster_motorbikes(
                [], np.empty((0, 2)), similarity_threshold=1.5
            )

    def test_rejects_invalid_minimum_cluster_size(self):
        with self.assertRaises(ValueError):
            cluster_motorbikes(
                [], np.empty((0, 2)), min_cluster_size=1
            )

    def test_same_image_crops_are_not_clustered(self):
        records = [
            make_record("crop-a", image_id="race-photo-1"),
            make_record("crop-b", image_id="race-photo-1"),
        ]
        vectors = np.asarray(
            [[1, 0], [1, 0]],
            dtype=np.float32,
        )

        result = cluster_motorbikes(
            records,
            vectors,
            similarity_threshold=0.90,
        )

        self.assertEqual(result.clustered_count, 0)
        self.assertEqual(result.unassigned_count, 2)
        self.assertEqual(result.clusters, ())

    def test_cluster_contains_at_most_one_crop_per_image(self):
        records = [
            make_record("crop-a", image_id="race-photo-1"),
            make_record("crop-b", image_id="race-photo-1"),
            make_record("crop-c", image_id="race-photo-2"),
        ]
        vectors = np.asarray(
            [[1, 0], [1, 0], [1, 0]],
            dtype=np.float32,
        )

        result = cluster_motorbikes(
            records,
            vectors,
            similarity_threshold=0.90,
        )

        self.assertEqual(result.clustered_count, 2)
        self.assertEqual(result.unassigned_count, 1)

        for cluster in result.clusters:
            image_ids = [
                member.image_id for member in cluster.members
            ]
            self.assertEqual(len(image_ids), len(set(image_ids)))


if __name__ == "__main__":
    unittest.main()
