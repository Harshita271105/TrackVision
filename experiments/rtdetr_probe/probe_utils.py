"""
probe_utils.py - pure helper functions for the RT-DETR probe (Stage 2B).

Everything here is plain Python: no model, no torch, no Transformers, no file
access. That is what makes it easy to unit-test. Coordinates are pixels in the
(EXIF-corrected) image, as (x1, y1, x2, y2) with (0, 0) at the top-left.
"""

from __future__ import annotations

import difflib
import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

Box = Tuple[float, float, float, float]  # (x1, y1, x2, y2)


@dataclass(frozen=True)
class Detection:
    """One detected object."""

    label_id: int
    label: str
    score: float
    box: Box

    @property
    def width(self) -> float:
        return self.box[2] - self.box[0]

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]


def resolve_class_ids(
    label_map: Dict[int, str], wanted: List[str]
) -> Tuple[Dict[str, int], Dict[str, List[str]]]:
    """Match wanted class names against a label map, case-insensitively.

    Returns (found, missing):
      found   - {wanted name: label id}, keyed by the name as it was requested
      missing - {wanted name: up to 3 similar label names, possibly empty}
    """
    by_name = {name.lower(): label_id for label_id, name in label_map.items()}
    found: Dict[str, int] = {}
    missing: Dict[str, List[str]] = {}
    for name in wanted:
        key = name.lower()
        if key in by_name:
            found[name] = by_name[key]
        else:
            missing[name] = difflib.get_close_matches(key, list(by_name), n=3, cutoff=0.4)
    return found, missing


def filter_detections(
    detections: Iterable[Detection],
    allowed_labels: Optional[Iterable[str]] = None,
    min_score: float = 0.0,
) -> List[Detection]:
    """Keep detections that have an allowed label and score >= min_score.

    allowed_labels: label names to keep (case-insensitive). None keeps every
        class; an empty collection keeps nothing.
    min_score: inclusive threshold, must be between 0 and 1.

    Returns a NEW list sorted by score, highest first. Detections with equal
    scores keep their input order. The input is not modified.
    """
    if not 0.0 <= min_score <= 1.0:
        raise ValueError(f"min_score must be between 0 and 1, got {min_score}")

    allowed = None if allowed_labels is None else {name.lower() for name in allowed_labels}
    kept = [
        d
        for d in detections
        if d.score >= min_score and (allowed is None or d.label.lower() in allowed)
    ]
    # sorted() is stable, also with reverse=True, so equal scores keep input order.
    return sorted(kept, key=lambda d: d.score, reverse=True)


def count_by_label(detections: Iterable[Detection]) -> Dict[str, int]:
    """Count detections per label, most frequent first (ties by name)."""
    counts = Counter(d.label for d in detections)
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def format_detection_line(detection: Detection) -> str:
    """One readable line: label, score, box and box size, all in pixels."""
    x1, y1, x2, y2 = detection.box
    return (
        f"{detection.label:<12} score={detection.score:.3f}  "
        f"box=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]  "
        f"size={detection.width:.1f}x{detection.height:.1f}px"
    )


def scale_box(box: Box, scale_x: float, scale_y: Optional[float] = None) -> Box:
    """Multiply box coordinates by scale factors (scale_y defaults to scale_x).

    Used to draw boxes on an enlarged copy of an image while keeping the
    reported coordinates in original pixels.
    """
    if scale_y is None:
        scale_y = scale_x
    for name, value in (("scale_x", scale_x), ("scale_y", scale_y)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a positive, finite number, got {value}")
    x1, y1, x2, y2 = box
    return (
        float(x1 * scale_x),
        float(y1 * scale_y),
        float(x2 * scale_x),
        float(y2 * scale_y),
    )