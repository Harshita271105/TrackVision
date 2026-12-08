"""Sequential, resumable batch processing for TrackVision images."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from src.image_loader import ImageLoader, load_oriented_image

from .cropper import CropConfig, crop_detections
from .image_ids import image_id_from_relative_path
from .manifest import DetectionManifest, ManifestConfig
from .schemas import ImageDetectionRecord


@dataclass(frozen=True)
class BatchRunSummary:
    """Counters describing one batch-processing run."""

    discovered_valid_images: int
    processed_successfully: int
    failed: int
    skipped_completed: int
    crops_saved: int
    unsupported_files: int
    loader_failures: int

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
        }


def _relative_source_path(path: str | Path, root: Path) -> str:
    """Return a normalized dataset-root-relative POSIX path."""
    try:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(f"image path {path!s} is outside dataset root {root!s}") from exc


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
) -> BatchRunSummary:
    """Detect objects in every supported image under ``input_dir``.

    The detector must expose ``model_id``, ``confidence_threshold`` and
    ``detect(PIL.Image)``. Processing is deliberately sequential.

    A successful manifest record is appended only after detection and crop
    generation both complete. Failed records remain retryable. Previously
    successful image IDs are skipped. The manifest's detector configuration
    fingerprint prevents accidental mixing of model configurations.
    """
    root = Path(input_dir).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Input directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {root}")

    model_id = getattr(detector, "model_id", None)
    threshold = getattr(detector, "confidence_threshold", None)
    if not isinstance(model_id, str) or not model_id.strip():
        raise TypeError("detector must expose a non-empty model_id")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError("detector must expose a numeric confidence_threshold")

    config = ManifestConfig(
        model_id=model_id,
        confidence_threshold=float(threshold),
        settings={"pipeline": "trackvision_batch_v1"},
    )
    manifest = DetectionManifest(manifest_path, config)
    loader = ImageLoader(root, recursive=recursive, deep_validate=deep_validate)

    successful = 0
    failed = 0
    skipped = 0
    crops_saved = 0
    discovered = 0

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
            detections = tuple(detector.detect(image))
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
            crop_results = crop_detections(
                image,
                record,
                crop_output_dir,
                config=crop_config,
            )
            manifest.append(record)
            successful += 1
            crops_saved += len(crop_results)
        except Exception as exc:
            error_record = _error_record(
                source_path=source_path,
                model_id=model_id,
                confidence_threshold=float(threshold),
                message=f"{type(exc).__name__}: {exc}",
                image_width=image.width if image is not None else None,
                image_height=image.height if image is not None else None,
                exif_orientation=image_meta.exif_orientation if image is not None else 1,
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
    )
