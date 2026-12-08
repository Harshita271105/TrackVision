"""Model-independent conversion of RT-DETR post-processing results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import Any

from .schemas import Detection


def _to_python_list(values: Any, field_name: str) -> list[Any]:
    """Convert tensor/array-like values to a Python list without importing them."""
    if hasattr(values, "tolist"):
        converted = values.tolist()
    else:
        try:
            converted = list(values)
        except TypeError as exc:
            raise TypeError(f"{field_name} must be an iterable or expose tolist()") from exc

    if not isinstance(converted, list):
        raise TypeError(f"{field_name} must convert to a list")
    return converted


def detections_from_postprocess(
    result: Mapping[str, Any],
    id2label: Mapping[int, str],
) -> tuple[Detection, ...]:
    """Convert one image's RT-DETR post-processing result to production schemas.

    Expected result keys:
      - scores: one-dimensional scores
      - labels: one-dimensional integer class IDs
      - boxes: (x1, y1, x2, y2) coordinates in target image pixels

    Coordinates must already be mapped by the processor to the EXIF-corrected
    image dimensions supplied as ``target_sizes`` during post-processing.
    Detection validation is delegated to the production schema.
    """
    if not isinstance(result, Mapping):
        raise TypeError("result must be a mapping")
    required = {"scores", "labels", "boxes"}
    missing = required - set(result)
    extra = set(result) - required
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing fields: {sorted(missing)}")
        if extra:
            details.append(f"unknown fields: {sorted(extra)}")
        raise ValueError("invalid post-processing result (" + "; ".join(details) + ")")

    if not isinstance(id2label, Mapping):
        raise TypeError("id2label must be a mapping")

    scores = _to_python_list(result["scores"], "scores")
    labels = _to_python_list(result["labels"], "labels")
    boxes = _to_python_list(result["boxes"], "boxes")

    if not (len(scores) == len(labels) == len(boxes)):
        raise ValueError(
            "scores, labels and boxes differ in length: "
            f"{len(scores)}, {len(labels)}, {len(boxes)}"
        )

    detections: list[Detection] = []
    for index, (score, raw_label_id, box) in enumerate(zip(scores, labels, boxes)):
        if isinstance(raw_label_id, bool) or not isinstance(raw_label_id, Integral):
            raise TypeError(f"labels[{index}] must be an integer class ID")
        label_id = int(raw_label_id)

        if label_id not in id2label:
            raise ValueError(f"label id {label_id} is not in the label map")
        label = id2label[label_id]
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"id2label[{label_id}] must be a non-empty string")

        if isinstance(box, (str, bytes)) or not isinstance(box, Sequence):
            raise TypeError(f"boxes[{index}] must be a sequence of four coordinates")
        if len(box) != 4:
            raise ValueError(f"boxes[{index}] must contain four coordinates")

        detections.append(
            Detection(
                label_id=label_id,
                label=label,
                score=score,
                box=tuple(box),
            )
        )

    return tuple(detections)
