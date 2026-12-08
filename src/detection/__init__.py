"""Production detection structures, identifiers, cropping, and manifest storage."""

from .image_ids import (
    image_id_for_path,
    image_id_from_relative_path,
    normalize_relative_path,
)
from .batch_runner import BatchRunSummary, run_batch
from .visualization import draw_detections, save_annotated_image
from .adapter import RTDetrDetector 
from .conversion import detections_from_postprocess
from .schemas import Box, Detection, ImageDetectionRecord
from .cropper import CropConfig, CropResult, clamp_box, crop_detections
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

__all__ = [
    "Box",
    "Detection",
    "ImageDetectionRecord",
    "CropConfig",
    "CropResult",
    "clamp_box",
    "crop_detections",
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
    "detections_from_postprocess",
    "RTDetrDetector",
    "draw_detections",
    "save_annotated_image",
    "BatchRunSummary",
    "run_batch",
]