"""Production detection data structures, identifiers, and manifest storage."""

from .image_ids import (
    image_id_for_path,
    image_id_from_relative_path,
    normalize_relative_path,
)
from .manifest import (
    MANIFEST_SCHEMA_VERSION,
    DetectionManifest,
    ImageAlreadyCompletedError,
    ManifestConfig,
    ManifestConfigMismatchError,
    ManifestError,
    ManifestFormatError,
    ManifestReadResult,
    read_manifest,
)
from .schemas import Box, Detection, ImageDetectionRecord

__all__ = [
    "Box",
    "Detection",
    "ImageDetectionRecord",
    "MANIFEST_SCHEMA_VERSION",
    "DetectionManifest",
    "ImageAlreadyCompletedError",
    "ManifestConfig",
    "ManifestConfigMismatchError",
    "ManifestError",
    "ManifestFormatError",
    "ManifestReadResult",
    "image_id_for_path",
    "image_id_from_relative_path",
    "normalize_relative_path",
    "read_manifest",
]
