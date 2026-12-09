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

__all__ = [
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
    "FaissEmbeddingIndex",
    "SimilarityResult",
    "ImageRetrievalResponse",
    "ImageRetriever",
]
