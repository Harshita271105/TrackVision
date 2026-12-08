"""Model-independent data schemas for detection and per-image results."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any, Optional, Tuple

from .image_ids import normalize_relative_path

Box = Tuple[float, float, float, float]
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{field_name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite")
    return result


@dataclass(frozen=True)
class Detection:
    """One detected object in EXIF-corrected image pixel coordinates.

    ``box`` is ``(x1, y1, x2, y2)`` with the origin at the top-left. Boxes
    may extend beyond image bounds; the cropper is responsible for clamping.
    Zero-area boxes are representable but should be rejected by the cropper.
    """

    label_id: int
    label: str
    score: float
    box: Box

    def __post_init__(self) -> None:
        if not _is_int(self.label_id) or self.label_id < 0:
            raise ValueError("label_id must be a non-negative integer")
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("label must be a non-empty string")

        score = _finite_number(self.score, "score")
        if not 0.0 <= score <= 1.0:
            raise ValueError("score must be between 0 and 1 inclusive")

        if isinstance(self.box, (str, bytes)) or not isinstance(self.box, Sequence):
            raise TypeError("box must be a sequence of four numeric coordinates")
        if len(self.box) != 4:
            raise ValueError("box must contain exactly four coordinates")
        coordinates = tuple(
            _finite_number(value, f"box[{index}]")
            for index, value in enumerate(self.box)
        )
        x1, y1, x2, y2 = coordinates
        if x2 < x1 or y2 < y1:
            raise ValueError("box coordinates must satisfy x2 >= x1 and y2 >= y1")

        object.__setattr__(self, "score", score)
        object.__setattr__(self, "box", coordinates)

    @property
    def width(self) -> float:
        return self.box[2] - self.box[0]

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary."""
        return {
            "label_id": self.label_id,
            "label": self.label,
            "score": self.score,
            "box": list(self.box),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Detection":
        """Build a Detection from a mapping with exactly the schema fields."""
        if not isinstance(value, Mapping):
            raise TypeError("detection data must be a mapping")
        expected = {"label_id", "label", "score", "box"}
        actual = set(value)
        missing = expected - actual
        extra = actual - expected
        if missing or extra:
            details = []
            if missing:
                details.append(f"missing fields: {sorted(missing)}")
            if extra:
                details.append(f"unknown fields: {sorted(extra)}")
            raise ValueError("invalid Detection fields (" + "; ".join(details) + ")")
        return cls(
            label_id=value["label_id"],
            label=value["label"],
            score=value["score"],
            box=value["box"],
        )


@dataclass(frozen=True)
class ImageDetectionRecord:
    """Detection results and source metadata for one dataset image.

    Successful records require image dimensions and EXIF orientation. Error
    records may omit those values if image decoding failed. ``source_path``
    is always stored as a normalized path relative to the dataset root.
    """

    image_id: str
    source_path: str
    model_id: str
    confidence_threshold: float
    detections: Tuple[Detection, ...] = ()
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    exif_orientation: Optional[int] = 1
    status: str = "ok"
    error: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.image_id, str) or not _SHA256_RE.fullmatch(self.image_id):
            raise ValueError("image_id must be a lowercase 64-character SHA-256 hex digest")

        canonical_path = normalize_relative_path(self.source_path)
        object.__setattr__(self, "source_path", canonical_path)

        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must be a non-empty string")

        threshold = _finite_number(self.confidence_threshold, "confidence_threshold")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1 inclusive")
        object.__setattr__(self, "confidence_threshold", threshold)

        if (self.image_width is None) != (self.image_height is None):
            raise ValueError("image_width and image_height must both be set or both be None")
        if self.image_width is not None:
            if not _is_int(self.image_width) or self.image_width <= 0:
                raise ValueError("image_width must be a positive integer")
            if not _is_int(self.image_height) or self.image_height <= 0:
                raise ValueError("image_height must be a positive integer")

        if self.exif_orientation is not None:
            if not _is_int(self.exif_orientation) or self.exif_orientation not in range(1, 9):
                raise ValueError("exif_orientation must be an integer from 1 to 8 or None")

        if self.status not in {"ok", "error"}:
            raise ValueError("status must be either 'ok' or 'error'")
        if self.status == "ok":
            if self.image_width is None or self.exif_orientation is None:
                raise ValueError("successful records require image dimensions and EXIF orientation")
            if self.error is not None:
                raise ValueError("successful records cannot contain an error message")
        else:
            if not isinstance(self.error, str) or not self.error.strip():
                raise ValueError("error records require a non-empty error message")
            if self.detections:
                raise ValueError("error records cannot contain detections")

        if isinstance(self.detections, (str, bytes)) or not isinstance(self.detections, Sequence):
            raise TypeError("detections must be a sequence of Detection objects")
        if any(not isinstance(item, Detection) for item in self.detections):
            raise TypeError("every detections item must be a Detection")
        object.__setattr__(self, "detections", tuple(self.detections))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary suitable for JSONL output."""
        return {
            "image_id": self.image_id,
            "source_path": self.source_path,
            "model_id": self.model_id,
            "confidence_threshold": self.confidence_threshold,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "exif_orientation": self.exif_orientation,
            "detections": [item.to_dict() for item in self.detections],
            "status": self.status,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ImageDetectionRecord":
        """Build a record from a mapping, validating its complete field set."""
        if not isinstance(value, Mapping):
            raise TypeError("image detection record data must be a mapping")
        expected = {
            "image_id", "source_path", "model_id", "confidence_threshold",
            "image_width", "image_height", "exif_orientation", "detections",
            "status", "error",
        }
        actual = set(value)
        missing = expected - actual
        extra = actual - expected
        if missing or extra:
            details = []
            if missing:
                details.append(f"missing fields: {sorted(missing)}")
            if extra:
                details.append(f"unknown fields: {sorted(extra)}")
            raise ValueError("invalid ImageDetectionRecord fields (" + "; ".join(details) + ")")

        raw_detections = value["detections"]
        if not isinstance(raw_detections, list):
            raise TypeError("detections must be a list")
        return cls(
            image_id=value["image_id"],
            source_path=value["source_path"],
            model_id=value["model_id"],
            confidence_threshold=value["confidence_threshold"],
            detections=tuple(Detection.from_dict(item) for item in raw_detections),
            image_width=value["image_width"],
            image_height=value["image_height"],
            exif_orientation=value["exif_orientation"],
            status=value["status"],
            error=value["error"],
        )
