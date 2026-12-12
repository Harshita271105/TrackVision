"""Tests for enhanced multi-region race-number OCR."""

import unittest

from PIL import Image

from src.association import BikeEntity
from src.ocr.enhanced import (
    EnhancedRaceNumberRecognizer,
    preprocess_for_race_ocr,
    select_best_race_number,
)
from src.ocr.schemas import OCRTextRegion, RaceNumberCandidate


class SequencedFakeOCRAdapter:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def read_text(self, image):
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return self.responses[idx]


def _sample_entity():
    return BikeEntity(
        entity_id="e" * 64,
        image_id="a" * 64,
        source_path="race_01.jpg",
        entity_index=0,
        bike_detection_index=0,
        rider_detection_index=None,
        bike_box=(10, 10, 190, 140),
        rider_box=None,
        full_box=(5, 5, 195, 145),
        livery_box=(20, 15, 180, 120),
        helmet_box=None,
        suit_box=None,
        ocr_boxes=((10, 10, 190, 140), (30, 10, 160, 100), (40, 30, 150, 120)),
        bike_score=0.90,
        rider_score=None,
        association_score=0.0,
    )


class EnhancedOCRTests(unittest.TestCase):
    def test_preprocess_upscales_small_crop(self):
        with Image.new("RGB", (60, 40), (30, 30, 30)) as small:
            out = preprocess_for_race_ocr(small, min_short_side=160)
            try:
                self.assertGreaterEqual(min(out.size), 160)
            finally:
                out.close()

    def test_early_stop_on_confident_primary_read(self):
        box = ((0, 0), (30, 0), (30, 20), (0, 20))
        adapter = SequencedFakeOCRAdapter([
            (OCRTextRegion("46", 0.91, box),),
        ])
        rec = EnhancedRaceNumberRecognizer(
            adapter,
            min_confidence=0.25,
            early_stop_confidence=0.68,
            max_fallback_passes=3,
        )
        with Image.new("RGB", (200, 150)) as img:
            res = rec.recognize_entity(img, _sample_entity())
        self.assertEqual(res.best_number, "46")
        self.assertEqual(res.regions_checked, 1)
        self.assertEqual(adapter.calls, 1)

    def test_fallback_checks_enhanced_and_subregions_when_first_pass_empty(self):
        box = ((0, 0), (30, 0), (30, 20), (0, 20))
        adapter = SequencedFakeOCRAdapter([
            (),  # raw primary fails
            (),  # enhanced primary fails
            (OCRTextRegion("#27", 0.78, box),),  # front fairing succeeds
        ])
        rec = EnhancedRaceNumberRecognizer(
            adapter,
            min_confidence=0.25,
            early_stop_confidence=0.68,
            max_fallback_passes=3,
        )
        with Image.new("RGB", (200, 150)) as img:
            res = rec.recognize_entity(img, _sample_entity())
        self.assertEqual(res.best_number, "27")
        self.assertGreaterEqual(res.regions_checked, 3)

    def test_prefers_two_digit_race_number_over_sponsor_year(self):
        c1 = RaceNumberCandidate("2026", 0.70, 0, "2026")
        c2 = RaceNumberCandidate("99", 0.65, 1, "99")
        winner, _ = select_best_race_number([(c1, 0.45), (c2, 0.70)], min_confidence=0.25)
        self.assertEqual(winner, "99")


if __name__ == "__main__":
    unittest.main()
