"""Model-independent cropping utilities for production detections.

Detection boxes are interpreted in EXIF-corrected image pixel coordinates.
Pass an image returned by ``load_oriented_image`` from ``src.image_loader``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Sequence

from PIL import Image

from .schemas import Detection, ImageDetectionRecord

CropBox = tuple[int, int, int, int]


def _finite_real(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{field_name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite")
    return result


def _positive_dimension(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer")
    if value <= 0:
        raise ValueError(f"{field_name} must be positive")
    return value


@dataclass(frozen=True)
class CropConfig:
    """Settings applied uniformly when saving detection crops."""

    padding_pixels: float = 0.0
    jpeg_quality: int = 90

    def __post_init__(self) -> None:
        padding = _finite_real(self.padding_pixels, "padding_pixels")
        if padding < 0:
            raise ValueError("padding_pixels must be non-negative")
        object.__setattr__(self, "padding_pixels", padding)

        if (
            isinstance(self.jpeg_quality, bool)
            or not isinstance(self.jpeg_quality, int)
        ):
            raise TypeError("jpeg_quality must be an integer")
        if not 1 <= self.jpeg_quality <= 95:
            raise ValueError("jpeg_quality must be between 1 and 95")


@dataclass(frozen=True)
class CropResult:
    """Metadata for one successfully saved detection crop."""

    detection_index: int
    detection: Detection
    box: CropBox
    path: Path


def clamp_box(
    box: Sequence[Real],
    image_size: tuple[int, int],
    padding_pixels: float = 0.0,
) -> CropBox | None:
    """Convert a floating-point box to a safe integer crop box.

    Coordinates use ``(x1, y1, x2, y2)`` and Pillow's right/bottom-exclusive
    convention. Left/top are rounded down and right/bottom up so fractional
    detector coordinates are not inadvertently clipped. Coordinates are
    clamped to the image boundaries. Returns ``None`` for zero-area boxes or
    boxes that lie wholly outside the image.
    """
    if isinstance(box, (str, bytes)) or not isinstance(box, Sequence):
        raise TypeError("box must be a sequence of four numeric coordinates")
    if len(box) != 4:
        raise ValueError("box must contain exactly four coordinates")

    x1, y1, x2, y2 = (
        _finite_real(value, f"box[{index}]")
        for index, value in enumerate(box)
    )
    if x2 < x1 or y2 < y1:
        raise ValueError("box coordinates must satisfy x2 >= x1 and y2 >= y1")
    if x2 == x1 or y2 == y1:
        return None

    if (
        isinstance(image_size, (str, bytes))
        or not isinstance(image_size, Sequence)
        or len(image_size) != 2
    ):
        raise TypeError("image_size must be a (width, height) pair")
    width = _positive_dimension(image_size[0], "image width")
    height = _positive_dimension(image_size[1], "image height")

    padding = _finite_real(padding_pixels, "padding_pixels")
    if padding < 0:
        raise ValueError("padding_pixels must be non-negative")

    left = max(0, min(width, math.floor(x1 - padding)))
    top = max(0, min(height, math.floor(y1 - padding)))
    right = max(0, min(width, math.ceil(x2 + padding)))
    bottom = max(0, min(height, math.ceil(y2 + padding)))

    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def _label_slug(label: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
    return slug or "object"


def crop_detections(
    image: Image.Image,
    record: ImageDetectionRecord,
    output_dir: str | Path,
    config: CropConfig | None = None,
) -> tuple[CropResult, ...]:
    """Crop and save all valid detections belonging to one image record.

    ``image`` must be EXIF-corrected and in the same pixel coordinate system
    used by the detections. The source image is never modified. Crops are
    written beneath ``output_dir/<image_id>/`` with deterministic names.
    Zero-area or wholly out-of-bounds boxes are skipped; other invalid input
    raises an exception rather than silently producing a bad crop.
    """
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a Pillow Image")
    if not isinstance(record, ImageDetectionRecord):
        raise TypeError("record must be an ImageDetectionRecord")
    if record.status != "ok":
        raise ValueError("cannot crop detections from an error record")
    if config is None:
        config = CropConfig()
    elif not isinstance(config, CropConfig):
        raise TypeError("config must be a CropConfig or None")

    destination = Path(output_dir) / record.image_id
    results: list[CropResult] = []
    image_size = image.size

    for index, detection in enumerate(record.detections):
        crop_box = clamp_box(
            detection.box,
            image_size,
            padding_pixels=config.padding_pixels,
        )
        if crop_box is None:
            continue

        destination.mkdir(parents=True, exist_ok=True)
        filename = (
            f"{record.image_id}_det-{index:04d}_"
            f"{_label_slug(detection.label)}.jpg"
        )
        output_path = destination / filename

        # JPEG does not support alpha, palette, or grayscale modes uniformly.
        # Convert only the crop, leaving the caller's source image untouched.
        with image.crop(crop_box) as cropped:
            rgb_crop = cropped.convert("RGB")
        try:
            rgb_crop.save(
                output_path,
                format="JPEG",
                quality=config.jpeg_quality,
                optimize=False,
            )
        finally:
            rgb_crop.close()

        results.append(
            CropResult(
                detection_index=index,
                detection=detection,
                box=crop_box,
                path=output_path,
            )
        )

    return tuple(results)
