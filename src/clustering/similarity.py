
"""Pairwise cosine similarity for normalized TrackVision embeddings."""

from __future__ import annotations

import numpy as np


NORMALIZATION_TOLERANCE = 1e-4


def cosine_similarity_matrix(
    vectors: np.ndarray,
) -> np.ndarray:
    """Calculate the pairwise cosine similarity matrix.

    Input vectors must be finite, non-zero, and L2-normalized.
    Returns a float32 matrix with values clipped to [-1, 1].
    """

    try:
        matrix = np.asarray(vectors, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("vectors must be a numeric 2D matrix") from exc

    if matrix.ndim != 2:
        raise ValueError("vectors must be a 2D matrix")

    if matrix.shape[1] == 0:
        raise ValueError("vectors must have at least one dimension")

    if not np.isfinite(matrix).all():
        raise ValueError("vectors contain non-finite values")

    if matrix.shape[0] == 0:
        return np.empty((0, 0), dtype=np.float32)

    norms = np.linalg.norm(matrix, axis=1)

    if np.any(norms <= 0):
        raise ValueError("vectors must have non-zero norm")

    if not np.all(
        np.abs(norms - 1.0) <= NORMALIZATION_TOLERANCE
    ):
        raise ValueError("all vectors must be L2-normalized")

    similarities = matrix @ matrix.T
    np.clip(similarities, -1.0, 1.0, out=similarities)

    # Remove small floating-point deviations from perfect self-similarity.
    np.fill_diagonal(similarities, 1.0)

    return np.ascontiguousarray(similarities, dtype=np.float32)
