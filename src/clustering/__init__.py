
"""Clustering functionality for TrackVision."""

from .bike_clustering import (
    BikeCluster,
    ClusteringResult,
    cluster_motorbikes,
)
from .scalable_clustering import (
    EntityAssignment,
    ScalableBikeCluster,
    ScalableClusteringResult,
    cluster_entities_scalable,
    compute_multisignal_pair_score,
)
from .similarity import cosine_similarity_matrix

__all__ = [
    "BikeCluster",
    "ClusteringResult",
    "EntityAssignment",
    "ScalableBikeCluster",
    "ScalableClusteringResult",
    "cluster_entities_scalable",
    "cluster_motorbikes",
    "compute_multisignal_pair_score",
    "cosine_similarity_matrix",
]
