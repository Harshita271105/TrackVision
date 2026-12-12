"""Enhanced offline race-number OCR with contrast normalization and multi-region fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image

from src.association.bike_rider import BikeEntity, crop_box_from_image
from .number_parser import parse_race_numbers
from .schemas import OCRTextRegion, RaceNumberCandidate


@dataclass(frozen=True)
class EntityOCRResult:
    """Aggregated race-number OCR outcome for one BikeEntity."""

    entity_id: str
    image_id: str
    best_number: str | None
    best_confidence: float
    candidates: tuple[RaceNumberCandidate, ...]
    regions_checked: int
    status: str = "ok"
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "image_id": self.image_id,
            "best_number": self.best_number,
            "best_confidence": self.best_confidence,
            "candidates": [
                {
                    "number": c.number,
                    "confidence": c.confidence,
                    "region_index": c.region_index,
                    "raw_text": c.raw_text,
                }
                for c in self.candidates
            ],
            "regions_checked": self.regions_checked,
            "status": self.status,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EntityOCRResult":
        candidates = tuple(
            RaceNumberCandidate(
                number=str(c["number"]),
                confidence=float(c["confidence"]),
                region_index=int(c["region_index"]),
                raw_text=str(c["raw_text"]),
            )
            for c in data.get("candidates", ())
        )
        return cls(
            entity_id=str(data["entity_id"]),
            image_id=str(data["image_id"]),
            best_number=data.get("best_number"),
            best_confidence=float(data.get("best_confidence", 0.0)),
            candidates=candidates,
            regions_checked=int(data.get("regions_checked", 0)),
            status=str(data.get("status", "ok")),
            error=data.get("error"),
        )


def preprocess_for_race_ocr(
    image: Image.Image,
    *,
    min_short_side: int = 160,
    max_long_side: int = 448,
    apply_clahe: bool = True,
) -> Image.Image:
    """Upscale tiny crops, bound huge crops, and normalize contrast for OCR."""
    rgb = image.convert("RGB")
    arr = np.asarray(rgb)
    h, w = arr.shape[:2]

    short_side = min(w, h)
    long_side = max(w, h)
    scale = 1.0
    if short_side < min_short_side:
        scale = min_short_side / max(1, short_side)
    if long_side * scale > max_long_side:
        scale = max_long_side / max(1, long_side)

    if abs(scale - 1.0) > 0.05:
        new_w = max(16, int(round(w * scale)))
        new_h = max(16, int(round(h * scale)))
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        arr = cv2.resize(arr, (new_w, new_h), interpolation=interp)

    if apply_clahe:
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_chan)
        merged = cv2.merge((l_eq, a_chan, b_chan))
        arr = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)

    return Image.fromarray(arr)


def _score_candidate(candidate: RaceNumberCandidate, region_pass: int) -> float:
    """Heuristic ranking combining OCR confidence with racing-number priors."""
    score = candidate.confidence
    digits = candidate.number

    # Motorcycle race numbers are predominantly 1-3 digits (0-999).
    if len(digits) <= 3:
        score += 0.05
    elif len(digits) == 4:
        # Penalize likely sponsor years (19xx, 20xx) or 4-digit model codes.
        if digits.startswith(("19", "20")):
            score -= 0.25
        else:
            score -= 0.08

    # Primary bike crop / front fairing pass gets slight tie-break preference.
    if region_pass == 0:
        score += 0.02

    return max(0.0, min(1.0, score))


def select_best_race_number(
    scored_candidates: Sequence[tuple[RaceNumberCandidate, float]],
    *,
    min_confidence: float = 0.25,
) -> tuple[str | None, float]:
    """Aggregate candidates by number string and choose the strongest one."""
    if not scored_candidates:
        return None, 0.0

    best_by_number: dict[str, list[tuple[float, float]]] = {}
    for cand, ranked_score in scored_candidates:
        if cand.confidence < min_confidence:
            continue
        best_by_number.setdefault(cand.number, []).append((cand.confidence, ranked_score))

    if not best_by_number:
        return None, 0.0

    winner: str | None = None
    winner_rank = -1.0
    winner_conf = 0.0
    for number, entries in sorted(best_by_number.items()):
        max_conf = max(c for c, _ in entries)
        max_rank = max(r for _, r in entries)
        # Multiple sub-regions agreeing on the same number boosts confidence slightly.
        support_bonus = min(0.10, 0.05 * (len(entries) - 1))
        total_rank = max_rank + support_bonus
        if total_rank > winner_rank or (total_rank == winner_rank and max_conf > winner_conf):
            winner = number
            winner_rank = total_rank
            winner_conf = min(1.0, max_conf + support_bonus * 0.5)

    return winner, float(winner_conf)


class EnhancedRaceNumberRecognizer:
    """Multi-pass race-number OCR over a BikeEntity's bike and fairing sub-regions."""

    def __init__(
        self,
        adapter: Any,
        *,
        min_confidence: float = 0.25,
        early_stop_confidence: float = 0.68,
        enable_enhanced_passes: bool = True,
        max_fallback_passes: int = 1,
    ) -> None:
        if adapter is None or not callable(getattr(adapter, "read_text", None)):
            raise TypeError("adapter must provide a callable read_text method")
        self.adapter = adapter
        self.min_confidence = float(min_confidence)
        self.early_stop_confidence = float(early_stop_confidence)
        self.enable_enhanced_passes = bool(enable_enhanced_passes)
        self.max_fallback_passes = max(0, int(max_fallback_passes))

    def _run_on_crop(
        self, crop: Image.Image
    ) -> tuple[tuple[OCRTextRegion, ...], tuple[RaceNumberCandidate, ...]]:
        regions = self.adapter.read_text(crop)
        candidates = parse_race_numbers(regions, min_confidence=self.min_confidence)
        return regions, candidates

    def recognize_entity(
        self,
        oriented_image: Image.Image,
        entity: BikeEntity,
    ) -> EntityOCRResult:
        """Extract race-number candidates from ``entity`` inside ``oriented_image``."""
        all_candidates: list[RaceNumberCandidate] = []
        scored: list[tuple[RaceNumberCandidate, float]] = []
        regions_checked = 0

        boxes = entity.ocr_boxes if entity.ocr_boxes else (entity.bike_box,)

        # Pass 0: bounded primary bike box (fast path).
        primary_crop = crop_box_from_image(oriented_image, boxes[0])
        if primary_crop is None:
            return EntityOCRResult(
                entity_id=entity.entity_id,
                image_id=entity.image_id,
                best_number=None,
                best_confidence=0.0,
                candidates=(),
                regions_checked=0,
            )

        try:
            bounded_primary = preprocess_for_race_ocr(
                primary_crop,
                min_short_side=160,
                max_long_side=448,
                apply_clahe=False,
            )
            try:
                regions_checked += 1
                _, cands = self._run_on_crop(bounded_primary)
            finally:
                bounded_primary.close()
            for cand in cands:
                all_candidates.append(cand)
                scored.append((cand, _score_candidate(cand, 0)))

            best_num, best_conf = select_best_race_number(
                scored, min_confidence=self.min_confidence
            )
            if best_num is not None and best_conf >= self.early_stop_confidence:
                return EntityOCRResult(
                    entity_id=entity.entity_id,
                    image_id=entity.image_id,
                    best_number=best_num,
                    best_confidence=best_conf,
                    candidates=tuple(all_candidates),
                    regions_checked=regions_checked,
                )

            if self.enable_enhanced_passes and self.max_fallback_passes > 0:
                fallback_done = 0
                # Pass 1: CLAHE-enhanced primary crop for glare / low-light
                enhanced_primary = preprocess_for_race_ocr(primary_crop, apply_clahe=True)
                try:
                    regions_checked += 1
                    fallback_done += 1
                    _, cands_enh = self._run_on_crop(enhanced_primary)
                    for cand in cands_enh:
                        all_candidates.append(cand)
                        scored.append((cand, _score_candidate(cand, 1)))
                finally:
                    enhanced_primary.close()

                best_num, best_conf = select_best_race_number(
                    scored, min_confidence=self.min_confidence
                )
                if best_num is not None and best_conf >= self.early_stop_confidence:
                    return EntityOCRResult(
                        entity_id=entity.entity_id,
                        image_id=entity.image_id,
                        best_number=best_num,
                        best_confidence=best_conf,
                        candidates=tuple(all_candidates),
                        regions_checked=regions_checked,
                    )

                # Additional sub-region passes (front/side plate) if budget allows
                for pass_idx, box in enumerate(boxes[1:], start=2):
                    if fallback_done >= self.max_fallback_passes:
                        break
                    sub_crop = crop_box_from_image(oriented_image, box)
                    if sub_crop is None:
                        continue
                    try:
                        proc = preprocess_for_race_ocr(sub_crop, apply_clahe=True)
                        try:
                            regions_checked += 1
                            fallback_done += 1
                            _, sub_cands = self._run_on_crop(proc)
                            for cand in sub_cands:
                                all_candidates.append(cand)
                                scored.append((cand, _score_candidate(cand, pass_idx)))
                        finally:
                            proc.close()
                    finally:
                        sub_crop.close()
        finally:
            primary_crop.close()

        best_num, best_conf = select_best_race_number(
            scored, min_confidence=self.min_confidence
        )
        return EntityOCRResult(
            entity_id=entity.entity_id,
            image_id=entity.image_id,
            best_number=best_num,
            best_confidence=best_conf,
            candidates=tuple(all_candidates),
            regions_checked=regions_checked,
        )
