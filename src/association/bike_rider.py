"""Rider-to-bike spatial association and multi-region sub-crop geometry."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from src.detection.cropper import CropBox, clamp_box
from src.detection.schemas import Box, Detection, ImageDetectionRecord
from src.detection.suppression import suppress_duplicate_detections


@dataclass(frozen=True)
class AssociationConfig:
    """Parameters governing duplicate suppression and rider-bike pairing."""

    bike_suppression_iou: float = 0.85
    bike_suppression_ios: float = 0.90
    person_suppression_iou: float = 0.80
    person_suppression_ios: float = 0.85
    min_bike_score: float = 0.25
    min_person_score: float = 0.20
    min_association_score: float = 0.22
    min_relative_bike_area: float = 0.0025
    min_bike_pixel_size: int = 12


@dataclass(frozen=True)
class BikeEntity:
    """One detected motorcycle paired with its associated rider and sub-regions."""

    entity_id: str
    image_id: str
    source_path: str
    entity_index: int
    bike_detection_index: int
    rider_detection_index: int | None
    bike_box: Box
    rider_box: Box | None
    full_box: Box
    livery_box: Box
    helmet_box: Box | None
    suit_box: Box | None
    ocr_boxes: tuple[Box, ...]
    bike_score: float
    rider_score: float | None
    association_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "image_id": self.image_id,
            "source_path": self.source_path,
            "entity_index": self.entity_index,
            "bike_detection_index": self.bike_detection_index,
            "rider_detection_index": self.rider_detection_index,
            "bike_box": list(self.bike_box),
            "rider_box": list(self.rider_box) if self.rider_box is not None else None,
            "full_box": list(self.full_box),
            "livery_box": list(self.livery_box),
            "helmet_box": list(self.helmet_box) if self.helmet_box is not None else None,
            "suit_box": list(self.suit_box) if self.suit_box is not None else None,
            "ocr_boxes": [list(box) for box in self.ocr_boxes],
            "bike_score": self.bike_score,
            "rider_score": self.rider_score,
            "association_score": self.association_score,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BikeEntity":
        return cls(
            entity_id=str(data["entity_id"]),
            image_id=str(data["image_id"]),
            source_path=str(data["source_path"]),
            entity_index=int(data["entity_index"]),
            bike_detection_index=int(data["bike_detection_index"]),
            rider_detection_index=(
                int(data["rider_detection_index"])
                if data["rider_detection_index"] is not None
                else None
            ),
            bike_box=tuple(float(v) for v in data["bike_box"]),  # type: ignore[arg-type]
            rider_box=(
                tuple(float(v) for v in data["rider_box"])  # type: ignore[arg-type]
                if data.get("rider_box") is not None
                else None
            ),
            full_box=tuple(float(v) for v in data["full_box"]),  # type: ignore[arg-type]
            livery_box=tuple(float(v) for v in data["livery_box"]),  # type: ignore[arg-type]
            helmet_box=(
                tuple(float(v) for v in data["helmet_box"])  # type: ignore[arg-type]
                if data.get("helmet_box") is not None
                else None
            ),
            suit_box=(
                tuple(float(v) for v in data["suit_box"])  # type: ignore[arg-type]
                if data.get("suit_box") is not None
                else None
            ),
            ocr_boxes=tuple(
                tuple(float(v) for v in box)  # type: ignore[misc]
                for box in data.get("ocr_boxes", ())
            ),
            bike_score=float(data["bike_score"]),
            rider_score=(
                float(data["rider_score"])
                if data.get("rider_score") is not None
                else None
            ),
            association_score=float(data["association_score"]),
        )


def make_entity_id(image_id: str, entity_index: int) -> str:
    """Create a deterministic SHA-256 ID for a bike entity in an image."""
    payload = f"{image_id}:entity-{entity_index}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _clamp_box_float(
    box: Box, image_width: int, image_height: int
) -> Box:
    x1, y1, x2, y2 = box
    cx1 = max(0.0, min(float(image_width), float(x1)))
    cy1 = max(0.0, min(float(image_height), float(y1)))
    cx2 = max(cx1, min(float(image_width), float(x2)))
    cy2 = max(cy1, min(float(image_height), float(y2)))
    return (cx1, cy1, cx2, cy2)


def _box_iou_and_ios(a: Box, b: Box) -> tuple[float, float]:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    area_a = max(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - inter
    smaller = min(area_a, area_b)
    iou = inter / union if union > 0 else 0.0
    ios = inter / smaller if smaller > 0 else 0.0
    return iou, ios


def compute_rider_bike_compatibility(bike: Box, person: Box) -> float:
    """Score how likely ``person`` is the active rider of ``bike``.

    Combines box overlap (IoU/IoS), horizontal center alignment, vertical
    riding-posture geometry (rider torso sits above/within the bike), and
    plausible relative scale. Rejects distant spectators and paddock pedestrians.
    """
    bx1, by1, bx2, by2 = bike
    px1, py1, px2, py2 = person
    bw = max(1.0, bx2 - bx1)
    bh = max(1.0, by2 - by1)
    pw = max(1.0, px2 - px1)
    ph = max(1.0, py2 - py1)

    bcx = 0.5 * (bx1 + bx2)
    bcy = 0.5 * (by1 + by2)
    pcx = 0.5 * (px1 + px2)
    pcy = 0.5 * (py1 + py2)

    # Hard geometric sanity filters:
    # 1. Person must not sit completely far above or below the bike.
    if py2 < by1 - 0.25 * bh or py1 > by2 + 0.10 * bh:
        return 0.0
    # 2. Horizontal distance between centers must stay within bike span.
    dx_norm = abs(pcx - bcx) / max(bw, pw)
    if dx_norm > 0.85:
        return 0.0
    # 3. Scale sanity: tiny background people (grandstand spectators) vs foreground bike.
    bike_area = bw * bh
    person_area = pw * ph
    area_ratio = person_area / max(1.0, bike_area)
    if area_ratio < 0.08 or area_ratio > 3.5:
        return 0.0

    iou, ios = _box_iou_and_ios(bike, person)
    horiz_overlap = max(0.0, min(bx2, px2) - max(bx1, px1)) / min(bw, pw)

    # Vertical expectation: rider center is typically near or slightly above bike center.
    dy_norm = abs(pcy - (by1 + 0.30 * bh)) / max(bh, ph)
    vert_score = max(0.0, 1.0 - dy_norm)
    horiz_score = max(0.0, 1.0 - dx_norm)

    # Scale sweet spot: rider box is roughly 0.25x to 1.4x bike box area.
    scale_score = 1.0 if 0.20 <= area_ratio <= 1.60 else max(0.0, 1.0 - abs(area_ratio - 0.7) * 0.4)

    score = (
        0.34 * ios
        + 0.16 * iou
        + 0.20 * horiz_overlap
        + 0.15 * horiz_score
        + 0.10 * vert_score
        + 0.05 * scale_score
    )
    return float(min(1.0, max(0.0, score)))


def derive_subregion_boxes(
    bike_box: Box,
    rider_box: Box | None,
    image_width: int,
    image_height: int,
) -> tuple[Box, Box, Box | None, Box | None, tuple[Box, ...]]:
    """Derive clamped pixel boxes for full, livery, helmet, suit, and OCR regions."""
    bx1, by1, bx2, by2 = _clamp_box_float(bike_box, image_width, image_height)
    bw = max(1.0, bx2 - bx1)
    bh = max(1.0, by2 - by1)

    if rider_box is not None:
        rx1, ry1, rx2, ry2 = _clamp_box_float(rider_box, image_width, image_height)
        rw = max(1.0, rx2 - rx1)
        rh = max(1.0, ry2 - ry1)

        pad_x = 0.04 * max(bw, rw)
        pad_y = 0.04 * max(bh, rh)
        full_box = _clamp_box_float(
            (
                min(bx1, rx1) - pad_x,
                min(by1, ry1) - pad_y,
                max(bx2, rx2) + pad_x,
                max(by2, ry2) + pad_y,
            ),
            image_width,
            image_height,
        )
        # Helmet: upper 34% of rider box, centered horizontally on rider.
        helmet_box = _clamp_box_float(
            (rx1 + 0.15 * rw, ry1, rx2 - 0.15 * rw, ry1 + 0.36 * rh),
            image_width,
            image_height,
        )
        # Suit / leathers: torso & upper legs (26%..78% height of rider box).
        suit_box = _clamp_box_float(
            (rx1 + 0.05 * rw, ry1 + 0.25 * rh, rx2 - 0.05 * rw, ry1 + 0.78 * rh),
            image_width,
            image_height,
        )
    else:
        pad_x = 0.05 * bw
        pad_y = 0.08 * bh
        full_box = _clamp_box_float(
            (bx1 - pad_x, by1 - pad_y, bx2 + pad_x, by2 + 0.03 * bh),
            image_width,
            image_height,
        )
        helmet_box = None
        suit_box = None

    # Livery / fairing crop: focus on the painted bodywork (upper 82% of bike box, trimmed slightly).
    livery_box = _clamp_box_float(
        (bx1 + 0.06 * bw, by1 + 0.04 * bh, bx2 - 0.06 * bw, by1 + 0.82 * bh),
        image_width,
        image_height,
    )

    # OCR candidate regions:
    # 1. Full bike box (slightly padded)
    # 2. Upper-front/center fairing (front number plate / windscreen)
    # 3. Mid-body fairing (side race number)
    # 4. Rear cowl / tail section
    ocr_candidates = [
        _clamp_box_float(
            (bx1 - 0.03 * bw, by1 - 0.03 * bh, bx2 + 0.03 * bw, by2 + 0.03 * bh),
            image_width,
            image_height,
        ),
        _clamp_box_float(
            (bx1 + 0.12 * bw, by1, bx2 - 0.12 * bw, by1 + 0.65 * bh),
            image_width,
            image_height,
        ),
        _clamp_box_float(
            (bx1 + 0.20 * bw, by1 + 0.15 * bh, bx2 - 0.15 * bw, by1 + 0.80 * bh),
            image_width,
            image_height,
        ),
    ]
    return full_box, livery_box, helmet_box, suit_box, tuple(ocr_candidates)


def associate_bikes_and_riders(
    record: ImageDetectionRecord,
    *,
    config: AssociationConfig | None = None,
) -> tuple[BikeEntity, ...]:
    """Build valid BikeEntity objects from one image's detections.

    Rejects unassociated crowd/paddock people and filters out duplicate or
    negligibly small background detections.
    """
    if record.status != "ok":
        return ()
    if config is None:
        config = AssociationConfig()

    width = record.image_width or 1
    height = record.image_height or 1
    image_area = float(width * height)

    # Suppress duplicate motorbikes and duplicate persons separately.
    bike_suppressed = suppress_duplicate_detections(
        record.detections,
        target_labels=("motorbike",),
        iou_threshold=config.bike_suppression_iou,
        ios_threshold=config.bike_suppression_ios,
    )
    person_suppressed = suppress_duplicate_detections(
        bike_suppressed.kept_detections,
        target_labels=("person",),
        iou_threshold=config.person_suppression_iou,
        ios_threshold=config.person_suppression_ios,
    )

    # Keep index mapping back to original record.detections for auditability.
    surviving: list[tuple[int, Detection]] = []
    for pos_in_bike_kept in person_suppressed.kept_indices:
        orig_idx = bike_suppressed.kept_indices[pos_in_bike_kept]
        surviving.append((orig_idx, record.detections[orig_idx]))

    bikes: list[tuple[int, Detection]] = []
    persons: list[tuple[int, Detection]] = []
    for orig_idx, det in surviving:
        label = det.label.lower()
        x1, y1, x2, y2 = det.box
        bw = x2 - x1
        bh = y2 - y1
        if label == "motorbike":
            if det.score < config.min_bike_score:
                continue
            if bw < config.min_bike_pixel_size or bh < config.min_bike_pixel_size:
                continue
            if (bw * bh) / max(1.0, image_area) < config.min_relative_bike_area and det.score < 0.45:
                continue
            bikes.append((orig_idx, det))
        elif label == "person":
            if det.score < config.min_person_score:
                continue
            persons.append((orig_idx, det))

    if not bikes:
        return ()

    # One-to-one optimal assignment between bikes and candidate riders.
    rider_for_bike: dict[int, tuple[int, Detection, float]] = {}
    if persons:
        compat = np.zeros((len(bikes), len(persons)), dtype=np.float64)
        for bi, (_, bdet) in enumerate(bikes):
            for pi, (_, pdet) in enumerate(persons):
                compat[bi, pi] = compute_rider_bike_compatibility(bdet.box, pdet.box)

        row_ind, col_ind = linear_sum_assignment(-compat)
        for bi, pi in zip(row_ind, col_ind):
            score = float(compat[bi, pi])
            if score >= config.min_association_score:
                orig_p_idx, pdet = persons[pi]
                rider_for_bike[bi] = (orig_p_idx, pdet, score)

    entities: list[BikeEntity] = []
    for entity_idx, (orig_b_idx, bdet) in enumerate(bikes):
        paired = rider_for_bike.get(entity_idx)
        rider_idx = paired[0] if paired is not None else None
        rider_box = paired[1].box if paired is not None else None
        rider_score = paired[1].score if paired is not None else None
        assoc_score = paired[2] if paired is not None else 0.0

        full_box, livery_box, helmet_box, suit_box, ocr_boxes = derive_subregion_boxes(
            bdet.box,
            rider_box,
            width,
            height,
        )

        entities.append(
            BikeEntity(
                entity_id=make_entity_id(record.image_id, entity_idx),
                image_id=record.image_id,
                source_path=record.source_path,
                entity_index=entity_idx,
                bike_detection_index=orig_b_idx,
                rider_detection_index=rider_idx,
                bike_box=bdet.box,
                rider_box=rider_box,
                full_box=full_box,
                livery_box=livery_box,
                helmet_box=helmet_box,
                suit_box=suit_box,
                ocr_boxes=ocr_boxes,
                bike_score=bdet.score,
                rider_score=rider_score,
                association_score=assoc_score,
            )
        )

    return tuple(entities)


def crop_box_from_image(
    image: Image.Image,
    box: Box,
    *,
    min_size: int = 8,
) -> Image.Image | None:
    """Safely crop ``box`` from an oriented Pillow image; returns RGB copy or None."""
    clamped: CropBox | None = clamp_box(box, image.size, padding_pixels=0.0)
    if clamped is None:
        return None
    left, top, right, bottom = clamped
    if (right - left) < min_size or (bottom - top) < min_size:
        return None
    with image.crop(clamped) as region:
        return region.convert("RGB")
