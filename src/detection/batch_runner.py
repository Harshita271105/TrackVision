
"""Sequential, resumable batch processing for TrackVision images."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

from PIL import Image

from src.image_loader import ImageLoader, load_oriented_image

from .cropper import CropConfig, crop_detections
from .image_ids import image_id_from_relative_path
from .manifest import DetectionManifest, ManifestConfig
from .schemas import ImageDetectionRecord
from .suppression import suppress_duplicate_detections


@dataclass(frozen=True)
class SuppressionAuditEntry:
    """Details of one detection removed during duplicate suppression."""

    source_path: str
    image_id: str
    suppressed_detection_index: int
    kept_detection_index: int
    suppressed_label: str
    suppressed_score: float
    kept_score: float
    iou: float
    ios: float


@dataclass(frozen=True)
class BatchRunSummary:
    """Counters and suppression audit from one batch-processing run."""

    discovered_valid_images: int
    processed_successfully: int
    failed: int
    skipped_completed: int
    crops_saved: int
    unsupported_files: int
    loader_failures: int
    detections_suppressed: int = 0
    suppression_audit: tuple[SuppressionAuditEntry, ...] = ()

    @property
    def attempted(self) -> int:
        return self.processed_successfully + self.failed

    def to_dict(self) -> dict[str, int]:
        return {
            "discovered_valid_images": self.discovered_valid_images,
            "processed_successfully": self.processed_successfully,
            "failed": self.failed,
            "skipped_completed": self.skipped_completed,
            "crops_saved": self.crops_saved,
            "unsupported_files": self.unsupported_files,
            "loader_failures": self.loader_failures,
            "attempted": self.attempted,
            "detections_suppressed": self.detections_suppressed,
        }


def _validate_overlap_threshold(value: object, field_name: str) -> float:
    """Validate an IoU or IoS threshold."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{field_name} must be a real number")

    result = float(value)

    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{field_name} must be finite and between 0 and 1")

    return result


def _relative_source_path(path: str | Path, root: Path) -> str:
    """Return a normalized dataset-root-relative POSIX path."""
    try:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(
            f"image path {path!s} is outside dataset root {root!s}"
        ) from exc


def _error_record(
    *,
    source_path: str,
    model_id: str,
    confidence_threshold: float,
    message: str,
    image_width: int | None = None,
    image_height: int | None = None,
    exif_orientation: int | None = 1,
) -> ImageDetectionRecord:
    return ImageDetectionRecord(
        image_id=image_id_from_relative_path(source_path),
        source_path=source_path,
        model_id=model_id,
        confidence_threshold=confidence_threshold,
        image_width=image_width,
        image_height=image_height,
        exif_orientation=exif_orientation,
        detections=(),
        status="error",
        error=message.strip() or "Unknown processing error",
    )


def run_batch(
    input_dir: str | Path,
    manifest_path: str | Path,
    crop_output_dir: str | Path,
    detector: Any,
    *,
    recursive: bool = True,
    deep_validate: bool = False,
    crop_config: CropConfig | None = None,
    suppression_enabled: bool = False,
    suppression_iou_threshold: float = 0.95,
    suppression_ios_threshold: float = 0.95,
) -> BatchRunSummary:
    """Detect objects in every supported image under ``input_dir``.

    The detector must expose ``model_id``, ``confidence_threshold`` and
    ``detect(PIL.Image)``. Processing is deliberately sequential.

    Duplicate suppression is optional and disabled by default. When enabled,
    only motorbike detections are considered. Higher-confidence detections are
    retained when IoU or IoS reaches its configured threshold.

    Suppression settings are included in the manifest configuration, so
    results from different suppression configurations cannot be mixed.

    A successful manifest record is appended only after detection and crop
    generation both complete. Failed records remain retryable. Previously
    successful image IDs are skipped.

    Suppression audit details are available in the returned summary.
    """

    root = Path(input_dir).resolve()

    if not root.exists():
        raise FileNotFoundError(
            f"Input directory does not exist: {root}"
        )

    if not root.is_dir():
        raise NotADirectoryError(
            f"Input path is not a directory: {root}"
        )

    model_id = getattr(detector, "model_id", None)
    threshold = getattr(detector, "confidence_threshold", None)

    if not isinstance(model_id, str) or not model_id.strip():
        raise TypeError("detector must expose a non-empty model_id")

    if isinstance(threshold, bool) or not isinstance(threshold, Real):
        raise TypeError(
            "detector must expose a numeric confidence_threshold"
        )

    if not isinstance(suppression_enabled, bool):
        raise TypeError("suppression_enabled must be a bool")

    iou_threshold = _validate_overlap_threshold(
        suppression_iou_threshold,
        "suppression_iou_threshold",
    )
    ios_threshold = _validate_overlap_threshold(
        suppression_ios_threshold,
        "suppression_ios_threshold",
    )

    # Preserve the original configuration when suppression is disabled.
    # This allows existing manifests to remain compatible.
    settings: dict[str, Any] = {
        "pipeline": "trackvision_batch_v1",
    }

    if suppression_enabled:
        settings["duplicate_suppression"] = {
            "enabled": True,
            "algorithm": "class_aware_iou_or_ios_greedy_v1",
            "target_labels": ["motorbike"],
            "iou_threshold": iou_threshold,
            "ios_threshold": ios_threshold,
        }

    config = ManifestConfig(
        model_id=model_id,
        confidence_threshold=float(threshold),
        settings=settings,
    )

    manifest = DetectionManifest(manifest_path, config)

    loader = ImageLoader(
        root,
        recursive=recursive,
        deep_validate=deep_validate,
    )

    successful = 0
    failed = 0
    skipped = 0
    crops_saved = 0
    discovered = 0
    detections_suppressed = 0
    suppression_audit: list[SuppressionAuditEntry] = []

    for image_meta in loader:
        discovered += 1

        source_path = _relative_source_path(image_meta.path, root)
        image_id = image_id_from_relative_path(source_path)

        if not manifest.should_process(image_id):
            skipped += 1
            continue

        image: Image.Image | None = None

        try:
            image = load_oriented_image(image_meta.path)

            # Run the original detector without modifying its output.
            original_detections = tuple(detector.detect(image))
            detections = original_detections

            suppression_entries: list[SuppressionAuditEntry] = []

            if suppression_enabled:
                suppression_result = suppress_duplicate_detections(
                    original_detections,
                    target_labels=("motorbike",),
                    iou_threshold=iou_threshold,
                    ios_threshold=ios_threshold,
                )

                detections = suppression_result.kept_detections

                for item in suppression_result.suppressed:
                    suppressed_detection = original_detections[
                        item.detection_index
                    ]
                    kept_detection = original_detections[
                        item.kept_detection_index
                    ]

                    suppression_entries.append(
                        SuppressionAuditEntry(
                            source_path=source_path,
                            image_id=image_id,
                            suppressed_detection_index=(
                                item.detection_index
                            ),
                            kept_detection_index=(
                                item.kept_detection_index
                            ),
                            suppressed_label=suppressed_detection.label,
                            suppressed_score=float(
                                suppressed_detection.score
                            ),
                            kept_score=float(kept_detection.score),
                            iou=item.overlap.iou,
                            ios=item.overlap.ios,
                        )
                    )

            # The detection manifest contains the retained detections.
            record = ImageDetectionRecord(
                image_id=image_id,
                source_path=source_path,
                model_id=model_id,
                confidence_threshold=float(threshold),
                detections=detections,
                image_width=image.width,
                image_height=image.height,
                exif_orientation=image_meta.exif_orientation,
                status="ok",
                error=None,
            )

            # Crops are generated only from retained detections.
            crop_results = crop_detections(
                image,
                record,
                crop_output_dir,
                config=crop_config,
            )

            # Commit the manifest only after crop generation succeeds.
            manifest.append(record)

            successful += 1
            crops_saved += len(crop_results)
            detections_suppressed += len(suppression_entries)
            suppression_audit.extend(suppression_entries)

        except Exception as exc:
            error_record = _error_record(
                source_path=source_path,
                model_id=model_id,
                confidence_threshold=float(threshold),
                message=f"{type(exc).__name__}: {exc}",
                image_width=image.width if image is not None else None,
                image_height=image.height if image is not None else None,
                exif_orientation=(
                    image_meta.exif_orientation
                    if image is not None
                    else 1
                ),
            )

            manifest.append(error_record)
            failed += 1

        finally:
            if image is not None:
                image.close()

    loader_failures = 0

    for failure in loader.failures:
        source_path = _relative_source_path(failure.path, root)
        image_id = image_id_from_relative_path(source_path)

        # Each loader failure must be checked using its own image ID.
        if not manifest.should_process(image_id):
            skipped += 1
            continue

        record = _error_record(
            source_path=source_path,
            model_id=model_id,
            confidence_threshold=float(threshold),
            message=f"{failure.error_type}: {failure.message}",
        )

        manifest.append(record)
        failed += 1
        loader_failures += 1

    return BatchRunSummary(
        discovered_valid_images=discovered,
        processed_successfully=successful,
        failed=failed,
        skipped_completed=skipped,
        crops_saved=crops_saved,
        unsupported_files=loader.summary.skipped_unsupported,
        loader_failures=loader_failures,
        detections_suppressed=detections_suppressed,
        suppression_audit=tuple(suppression_audit),
    )
