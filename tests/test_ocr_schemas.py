"""Tests for OCR data schemas."""

import unittest

from src.ocr.schemas import OCRTextRegion, RaceNumberCandidate


class OCRSchemaTests(unittest.TestCase):

    def setUp(self):
        self.box = (
            (0.0, 0.0),
            (100.0, 0.0),
            (100.0, 40.0),
            (0.0, 40.0),
        )

    def test_valid_ocr_region(self):
        region = OCRTextRegion("46", 0.95, self.box)

        self.assertEqual(region.text, "46")
        self.assertEqual(region.confidence, 0.95)
        self.assertEqual(len(region.box), 4)

    def test_rejects_empty_text(self):
        with self.assertRaises(ValueError):
            OCRTextRegion(" ", 0.9, self.box)

    def test_rejects_invalid_confidence(self):
        with self.assertRaises(ValueError):
            OCRTextRegion("46", 1.5, self.box)

    def test_rejects_invalid_box(self):
        with self.assertRaises(ValueError):
            OCRTextRegion("46", 0.9, ((0, 0), (10, 10)))

    def test_valid_race_number_candidate(self):
        candidate = RaceNumberCandidate("46", 0.95, 0, "#46")

        self.assertEqual(candidate.number, "46")
        self.assertEqual(candidate.region_index, 0)

    def test_rejects_non_numeric_number(self):
        with self.assertRaises(ValueError):
            RaceNumberCandidate("A46", 0.9, 0, "A46")

    def test_rejects_invalid_region_index(self):
        with self.assertRaises(ValueError):
            RaceNumberCandidate("46", 0.9, -1, "46")

    def test_rejects_empty_raw_text(self):
        with self.assertRaises(ValueError):
            RaceNumberCandidate("46", 0.9, 0, " ")


if __name__ == "__main__":
    unittest.main()