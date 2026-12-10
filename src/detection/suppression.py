
"""Class-aware duplicate detection suppression using IoU and IoS."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from collections.abc import Sequence

from .schemas import Detection


@dataclass(frozen=True)
class OverlapMetrics:
    iou: float
    ios: float


@dataclass(frozen=True)
class SuppressedDetection:
    detection_index: int
    kept_detection_index: int
    overlap: OverlapMetrics


@dataclass(frozen=True)
class SuppressionResult:
    kept_detections: tuple[Detection, ...]
    kept_indices: tuple[int, ...]
    suppressed: tuple[SuppressedDetection, ...]

    @property
    def suppressed_count(self) -> int:
        return len(self.suppressed)


def calculate_overlap(
    first: Detection,
    second: Detection,
) -> OverlapMetrics:
    """Calculate Intersection over Union and Intersection over Smaller Box."""

    if not isinstance(first, Detection) or not isinstance(second, Detection):
        raise TypeError("both inputs must be Detection objects")

    ax1, ay1, ax2, ay2 = first.box
    bx1, by1, bx2, by2 = second.box

    intersection_width = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    intersection_height = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = intersection_width * intersection_height

    area_a = first.width * first.height
    area_b = second.width * second.height

    union = area_a + area_b - intersection
    smaller_area = min(area_a, area_b)

    iou = intersection / union if union > 0 else 0.0
    ios = intersection / smaller_area if smaller_area > 0 else 0.0

    return OverlapMetrics(
        iou=min(1.0, max(0.0, iou)),
        ios=min(1.0, max(0.0, ios)),
    )


def suppress_duplicate_detections(
    detections: Sequence[Detection],
    *,
    target_labels: Sequence[str] = ("motorbike",),
    iou_threshold: float = 0.95,
    ios_threshold: float = 0.95,
) -> SuppressionResult:
    """Remove highly overlapping same-class detections.

    A lower-confidence detection is suppressed when its IoU OR IoS with an
    already-kept detection of the same target class reaches its threshold.

    Higher-confidence detections take priority. Original ordering is
    preserved in the returned kept_detections.

    This utility is opt-in and does not modify the input detections.
    """

    if isinstance(detections, (str, bytes)) or not isinstance(
        detections, Sequence
    ):
        raise TypeError("detections must be a sequence")

    if any(not isinstance(item, Detection) for item in detections):
        raise TypeError("every item must be a Detection")

    if isinstance(target_labels, (str, bytes)) or not isinstance(
        target_labels, Sequence
    ):
        raise TypeError("target_labels must be a sequence of strings")

    if not target_labels or any(
        not isinstance(label, str) or not label.strip()
        for label in target_labels
    ):
        raise ValueError("target_labels must contain non-empty strings")

    def validate_threshold(value: object, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be numeric")

        result = float(value)

        if not 0.0 <= result <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1")

        return result

    iou_limit = validate_threshold(iou_threshold, "iou_threshold")
    ios_limit = validate_threshold(ios_threshold, "ios_threshold")
    labels = set(target_labels)

    # Highest confidence first; original index resolves ties.
    candidates = sorted(
        (
            index
            for index, item in enumerate(detections)
            if item.label in labels
        ),
        key=lambda index: (-detections[index].score, index),
    )

    kept_target_indices: list[int] = []
    suppressed: list[SuppressedDetection] = []

    for candidate_index in candidates:
        candidate = detections[candidate_index]
        duplicate_of = None

        for kept_index in kept_target_indices:
            kept = detections[kept_index]

            if candidate.label != kept.label:
                continue

            overlap = calculate_overlap(candidate, kept)

            if overlap.iou >= iou_limit or overlap.ios >= ios_limit:
                duplicate_of = SuppressedDetection(
                    detection_index=candidate_index,
                    kept_detection_index=kept_index,
                    overlap=overlap,
                )
                break

        if duplicate_of is None:
            kept_target_indices.append(candidate_index)
        else:
            suppressed.append(duplicate_of)

    suppressed_indices = {item.detection_index for item in suppressed}
    kept_indices = tuple(
        index for index in range(len(detections))
        if index not in suppressed_indices
    )

    return SuppressionResult(
        kept_detections=tuple(detections[index] for index in kept_indices),
        kept_indices=kept_indices,
        suppressed=tuple(
            sorted(suppressed, key=lambda item: item.detection_index)
        ),
    )
