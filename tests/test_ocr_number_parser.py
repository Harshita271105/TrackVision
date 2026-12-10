
"""Tests for race-number parsing."""

import unittest

from src.ocr.schemas import OCRTextRegion
from src.ocr.number_parser import parse_race_numbers


class RaceNumberParserTests(unittest.TestCase):

    def setUp(self):
        self.box = (
            (0, 0), (100, 0), (100, 40), (0, 40)
        )

    def region(self, text, confidence=0.95):
        return OCRTextRegion(text, confidence, self.box)

    def test_plain_number(self):
        result = parse_race_numbers([self.region("46")])
        self.assertEqual(result[0].number, "46")

    def test_hash_prefixed_number(self):
        result = parse_race_numbers([self.region("#46")])
        self.assertEqual(result[0].number, "46")

    def test_number_with_surrounding_text(self):
        result = parse_race_numbers([self.region("BIKE 46")])
        self.assertEqual(result[0].number, "46")

    def test_ignores_embedded_alphanumeric_digits(self):
        result = parse_race_numbers([self.region("A46")])
        self.assertEqual(result, ())

    def test_ignores_numbers_longer_than_four_digits(self):
        result = parse_race_numbers([self.region("12345")])
        self.assertEqual(result, ())

    def test_multiple_numbers(self):
        result = parse_race_numbers([self.region("BIKE 46 / 27")])
        self.assertEqual([item.number for item in result], ["46", "27"])

    def test_confidence_filter(self):
        regions = [
            self.region("46", 0.95),
            self.region("27", 0.40),
        ]
        result = parse_race_numbers(regions, min_confidence=0.80)
        self.assertEqual([item.number for item in result], ["46"])

    def test_preserves_region_index_and_raw_text(self):
        regions = [
            self.region("NO NUMBER"),
            self.region("#46"),
        ]
        result = parse_race_numbers(regions)
        self.assertEqual(result[0].region_index, 1)
        self.assertEqual(result[0].raw_text, "#46")

    def test_rejects_invalid_region(self):
        with self.assertRaises(TypeError):
            parse_race_numbers(["46"])

    def test_rejects_invalid_confidence_threshold(self):
        with self.assertRaises(ValueError):
            parse_race_numbers([], min_confidence=1.5)


if __name__ == "__main__":
    unittest.main()
