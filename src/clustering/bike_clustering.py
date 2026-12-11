
"""Experimental complete-linkage clustering for motorbike embeddings."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from numbers import Real
from typing import Sequence

import numpy as np

from src.embeddings.storage import EmbeddingRecord
from .similarity import cosine_similarity_matrix


@dataclass(frozen=True)
class BikeCluster:
    """A provisional visual group of motorbike crops."""

    cluster_id: str
    members: tuple[EmbeddingRecord, ...]
    minimum_pairwise_similarity: float


@dataclass(frozen=True)
class ClusteringResult:
    """Clusters and records that could not form a qualifying group."""

    clusters: tuple[BikeCluster, ...]
    unassigned: tuple[EmbeddingRecord, ...]

    @property
    def clustered_count(self) -> int:
        return sum(len(cluster.members) for cluster in self.clusters)

    @property
    def unassigned_count(self) -> int:
        return len(self.unassigned)


def _cluster_id(crop_ids: Sequence[str]) -> str:
    """Create a deterministic ID based on sorted crop IDs."""
    identity = "\n".join(sorted(crop_ids)).encode("utf-8")
    return "bike-" + hashlib.sha256(identity).hexdigest()[:16]


def cluster_motorbikes(
    records: Sequence[EmbeddingRecord],
    vectors: np.ndarray,
    *,
    similarity_threshold: float = 0.90,
    min_cluster_size: int = 2,
) -> ClusteringResult:
    """Group motorbike embeddings using complete-linkage similarity.

    Only records labelled ``motorbike`` are considered. Person embeddings
    are ignored. Vectors must align positionally with ``records`` and must
    already be L2-normalized.

    This exact implementation is intended for small experimental datasets.
    Its pairwise similarity matrix requires O(n^2) memory, and repeated
    complete-linkage comparisons are not intended for 30,000 crops.
    """

    if isinstance(similarity_threshold, bool) or not isinstance(
        similarity_threshold, Real
    ):
        raise TypeError("similarity_threshold must be numeric")

    threshold = float(similarity_threshold)
    if not math.isfinite(threshold) or not -1.0 <= threshold <= 1.0:
        raise ValueError("similarity_threshold must be between -1 and 1")

    if (
        isinstance(min_cluster_size, bool)
        or not isinstance(min_cluster_size, int)
        or min_cluster_size < 2
    ):
        raise ValueError("min_cluster_size must be an integer of at least 2")

    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of EmbeddingRecord objects")

    all_records = tuple(records)
    if any(not isinstance(record, EmbeddingRecord) for record in all_records):
        raise TypeError("every record must be an EmbeddingRecord")

    try:
        matrix = np.asarray(vectors, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("vectors must be a numeric 2D matrix") from exc

    if matrix.ndim != 2 or matrix.shape[0] != len(all_records):
        raise ValueError("vectors must have one row for every record")

    bike_positions = [
        index
        for index, record in enumerate(all_records)
        if record.label == "motorbike"
    ]

    bike_records = [all_records[index] for index in bike_positions]

    if not bike_records:
        return ClusteringResult(clusters=(), unassigned=())

    crop_ids = [record.crop_id for record in bike_records]
    if len(crop_ids) != len(set(crop_ids)):
        raise ValueError("motorbike crop IDs must be unique")

    # Sort by stable crop ID so equal-score decisions are reproducible.
    ordered_positions = sorted(
        range(len(bike_records)),
        key=lambda index: bike_records[index].crop_id,
    )

    bike_records = [bike_records[index] for index in ordered_positions]
    original_positions = [bike_positions[index] for index in ordered_positions]
    bike_vectors = matrix[original_positions]

    similarities = cosine_similarity_matrix(bike_vectors)

    # Each initial cluster contains one vector index.
    active_clusters: list[list[int]] = [
        [index] for index in range(len(bike_records))
    ]

    def cluster_key(indices: list[int]) -> tuple[str, ...]:
        return tuple(sorted(bike_records[index].crop_id for index in indices))

    while True:
        best_candidate = None

        for left_index in range(len(active_clusters)):
            for right_index in range(left_index + 1, len(active_clusters)):
                left = active_clusters[left_index]
                right = active_clusters[right_index]
                left_image_ids = {
                    bike_records[index].image_id for index in left
                }
                right_image_ids = {
                    bike_records[index].image_id for index in right
                }
                if not left_image_ids.isdisjoint(right_image_ids):
                    continue

                cross_similarities = similarities[np.ix_(left, right)]
                minimum_similarity = float(np.min(cross_similarities))

                if minimum_similarity < threshold:
                    continue

                left_key = cluster_key(left)
                right_key = cluster_key(right)
                merged_key = tuple(sorted(left_key + right_key))

                # Prefer the strongest complete-link merge. Stable keys
                # resolve exact ties deterministically.
                candidate_key = (
                    -minimum_similarity,
                    merged_key,
                    left_key,
                    right_key,
                )

                if best_candidate is None or candidate_key < best_candidate[0]:
                    best_candidate = (
                        candidate_key,
                        left_index,
                        right_index,
                    )

        if best_candidate is None:
            break

        _, left_index, right_index = best_candidate

        merged = sorted(
            active_clusters[left_index] + active_clusters[right_index]
        )

        active_clusters.pop(right_index)
        active_clusters.pop(left_index)
        active_clusters.append(merged)
        active_clusters.sort(key=cluster_key)

    clusters = []
    unassigned = []

    for indices in active_clusters:
        members = tuple(bike_records[index] for index in indices)

        if len(members) < min_cluster_size:
            unassigned.extend(members)
            continue

        cluster_similarities = similarities[np.ix_(indices, indices)]
        upper_triangle = cluster_similarities[
            np.triu_indices(len(indices), k=1)
        ]

        clusters.append(
            BikeCluster(
                cluster_id=_cluster_id([item.crop_id for item in members]),
                members=members,
                minimum_pairwise_similarity=float(upper_triangle.min()),
            )
        )

    clusters.sort(key=lambda cluster: cluster.cluster_id)
    unassigned.sort(key=lambda record: record.crop_id)

    return ClusteringResult(
        clusters=tuple(clusters),
        unassigned=tuple(unassigned),
    )
