
"""Resumable OCR batch processing for detected motorbike crops."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from src.detection.manifest import read_manifest

from .manifest import OCRCropRecord, OCRManifest, OCRManifestConfig


_CROP_FILENAME = re.compile(
    r"^(?P<image_id>[0-9a-f]{64})_det-(?P<index>\d{4})_motorbike\.jpg$"
)


@dataclass(frozen=True)
class OCRBatchSummary:
    """Counters describing one OCR batch run."""

    discovered_crops: int
    processed_successfully: int
    failed: int
    skipped_completed: int
    candidates_found: int

    @property
    def attempted(self) -> int:
        return self.processed_successfully + self.failed

    def to_dict(self) -> dict[str, int]:
        return {
            "discovered_crops": self.discovered_crops,
            "processed_successfully": self.processed_successfully,
            "failed": self.failed,
            "skipped_completed": self.skipped_completed,
            "candidates_found": self.candidates_found,
            "attempted": self.attempted,
        }


def _crop_id(image_id: str, detection_index: int, crop_path: str) -> str:
    """Return a deterministic identifier for one motorbike crop."""
    identity = f"{image_id}:{detection_index}:{crop_path}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _discover_crops(
    crop_root: Path,
    detection_records: dict[str, Any],
) -> list[tuple[Path, str, int, Any, str]]:
    """Validate crop filenames and their corresponding detection records."""

    entries = []

    for path in sorted(crop_root.rglob("*_motorbike.jpg")):
        match = _CROP_FILENAME.fullmatch(path.name)

        if match is None:
            raise ValueError(f"Invalid motorbike crop filename: {path}")

        image_id = match.group("image_id")
        detection_index = int(match.group("index"))

        if path.parent.name != image_id:
            raise ValueError(
                f"Crop directory does not match image ID: {path}"
            )

        detection_record = detection_records.get(image_id)

        if detection_record is None:
            raise ValueError(
                f"No detection manifest record found for crop: {path}"
            )

        if detection_record.status != "ok":
            raise ValueError(
                f"Crop belongs to a failed detection record: {path}"
            )

        if detection_index >= len(detection_record.detections):
            raise ValueError(
                f"Detection index is outside the manifest record: {path}"
            )

        detection = detection_record.detections[detection_index]

        if detection.label != "motorbike":
            raise ValueError(
                f"Crop maps to {detection.label!r}, not motorbike: {path}"
            )

        relative_path = path.relative_to(crop_root).as_posix()

        entries.append(
            (
                path,
                image_id,
                detection_index,
                detection_record,
                relative_path,
            )
        )

    return entries


def run_ocr_batch(
    crop_root: str | Path,
    detection_manifest_path: str | Path,
    ocr_manifest_path: str | Path,
    recognizer: Any,
    config: OCRManifestConfig,
) -> OCRBatchSummary:
    """Recognize possible race numbers in motorbike crops.

    The detection manifest is read-only. OCR outcomes are appended to a
    separate manifest. Successful crops are skipped on subsequent runs;
    failed crops are eligible for retry.
    """

    root = Path(crop_root).resolve()

    if not root.exists():
        raise FileNotFoundError(f"Crop directory does not exist: {root}")

    if not root.is_dir():
        raise NotADirectoryError(root)

    if not callable(getattr(recognizer, "recognize", None)):
        raise TypeError("recognizer must provide a callable recognize method")

    if not isinstance(config, OCRManifestConfig):
        raise TypeError("config must be an OCRManifestConfig")

    recognizer_threshold = getattr(recognizer, "min_confidence", None)

    if recognizer_threshold is not None and float(
        recognizer_threshold
    ) != config.min_confidence:
        raise ValueError(
            "recognizer min_confidence does not match OCR manifest config"
        )

    detection_snapshot = read_manifest(detection_manifest_path)

    crop_entries = _discover_crops(
        root,
        detection_snapshot.latest_records,
    )

    manifest = OCRManifest(ocr_manifest_path, config)

    successful = 0
    failed = 0
    skipped = 0
    candidates_found = 0

    for path, image_id, detection_index, detection_record, relative_path in crop_entries:
        crop_id = _crop_id(image_id, detection_index, relative_path)

        if not manifest.should_process(crop_id):
            skipped += 1
            continue

        try:
            with Image.open(path) as image:
                result = recognizer.recognize(image)

            record = OCRCropRecord(
                crop_id=crop_id,
                image_id=image_id,
                source_path=detection_record.source_path,
                crop_path=relative_path,
                detection_index=detection_index,
                regions=result.regions,
                candidates=result.candidates,
                status="ok",
                error=None,
            )

            manifest.append(record)
            successful += 1
            candidates_found += len(result.candidates)

        except Exception as exc:
            error_record = OCRCropRecord(
                crop_id=crop_id,
                image_id=image_id,
                source_path=detection_record.source_path,
                crop_path=relative_path,
                detection_index=detection_index,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
            )

            manifest.append(error_record)
            failed += 1

    return OCRBatchSummary(
        discovered_crops=len(crop_entries),
        processed_successfully=successful,
        failed=failed,
        skipped_completed=skipped,
        candidates_found=candidates_found,
    )
