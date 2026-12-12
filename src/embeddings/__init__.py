"""Image embedding extraction, storage, vector search and retrieval."""

from .preprocessing import (
    DEFAULT_IMAGE_SIZE,
    DEFAULT_PADDING_COLOR,
    resize_and_pad,
)
from .adapter import (
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_MODEL_ID,
    DinoV2Embedder,
)
from .storage import (
    DuplicateCropError,
    EmbeddingRecord,
    EmbeddingStore,
    EmbeddingStoreError,
    InvalidEmbeddingError,
)
from .batch_runner import (
    EmbeddingBatchError,
    EmbeddingBatchSummary,
    run_embedding_batch,
)
from .vector_index import (
    FaissEmbeddingIndex,
    SimilarityResult,
)
from .retrieval import (
    ImageRetrievalResponse,
    ImageRetriever,
)
from .multi_region import (
    COLOR_SIGNATURE_DIM,
    EntityFeatureMatrices,
    EntityFeatureRecord,
    EntityFeatureStore,
    compute_hsv_color_signature,
    extract_entity_features_for_image,
)

__all__ = [
    "COLOR_SIGNATURE_DIM",
    "DEFAULT_IMAGE_SIZE",
    "DEFAULT_PADDING_COLOR",
    "resize_and_pad",
    "DEFAULT_EMBEDDING_DIMENSION",
    "DEFAULT_MODEL_ID",
    "DinoV2Embedder",
    "DuplicateCropError",
    "EmbeddingRecord",
    "EmbeddingStore",
    "EmbeddingStoreError",
    "InvalidEmbeddingError",
    "EmbeddingBatchError",
    "EmbeddingBatchSummary",
    "run_embedding_batch",
    "EntityFeatureMatrices",
    "EntityFeatureRecord",
    "EntityFeatureStore",
    "FaissEmbeddingIndex",
    "SimilarityResult",
    "ImageRetrievalResponse",
    "ImageRetriever",
    "compute_hsv_color_signature",
    "extract_entity_features_for_image",
]
