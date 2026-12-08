"""Production detection data structures and path-based image identifiers."""

from .image_ids import (
    image_id_for_path,
    image_id_from_relative_path,
    normalize_relative_path,
)
from .schemas import Box, Detection, ImageDetectionRecord

__all__ = [
    "Box",
    "Detection",
    "ImageDetectionRecord",
    "image_id_for_path",
    "image_id_from_relative_path",
    "normalize_relative_path",
]
