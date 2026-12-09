"""Image embedding extraction components."""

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

__all__ = [
    "DEFAULT_IMAGE_SIZE",
    "DEFAULT_PADDING_COLOR",
    "resize_and_pad",
    "DEFAULT_EMBEDDING_DIMENSION",
    "DEFAULT_MODEL_ID",
    "DinoV2Embedder",
]
