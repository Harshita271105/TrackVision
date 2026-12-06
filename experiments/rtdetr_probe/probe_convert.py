"""
probe_convert.py - converts RT-DETR post-processing output into Detection objects.

Model-free: it only needs objects with a .tolist() method (torch tensors, numpy
arrays) or plain lists, so it can be unit-tested without importing torch.
"""

from __future__ import annotations

from typing import Any, List, Mapping

from probe_utils import Detection


def _to_list(values: Any) -> list:
    """Tensor/array -> nested Python lists; any other iterable -> list."""
    if hasattr(values, "tolist"):
        return values.tolist()
    return list(values)


def detections_from_postprocess(
    result: Mapping[str, Any], id2label: Mapping[int, str]
) -> List[Detection]:
    """Convert ONE image's post_process_object_detection() result.

    result:   dict with "scores" (N,), "labels" (N,) and "boxes" (N, 4); boxes are
              (x1, y1, x2, y2) in pixels of the image passed as target_sizes.
    id2label: label id -> class name, from the model's config.

    Raises ValueError if the three fields differ in length, a box does not have
    four values, or a label id is not in id2label. Input order is preserved.
    """
    scores = _to_list(result["scores"])
    labels = _to_list(result["labels"])
    boxes = _to_list(result["boxes"])

    if not (len(scores) == len(labels) == len(boxes)):
        raise ValueError(
            f"scores, labels and boxes differ in length: "
            f"{len(scores)}, {len(labels)}, {len(boxes)}"
        )

    detections: List[Detection] = []
    for score, label_id, box in zip(scores, labels, boxes):
        label_id = int(label_id)
        if label_id not in id2label:
            raise ValueError(f"label id {label_id} is not in the label map")
        if len(box) != 4:
            raise ValueError(f"expected 4 box values, got {len(box)}")
        detections.append(
            Detection(
                label_id=label_id,
                label=id2label[label_id],
                score=float(score),
                box=tuple(float(v) for v in box),
            )
        )
    return detections