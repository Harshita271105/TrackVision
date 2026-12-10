
"""Tests for the race-number recognition workflow."""

import unittest

from PIL import Image

from src.ocr.recognizer import RaceNumberRecognizer
from src.ocr.schemas import OCRTextRegion


class FakeAdapter:
    def __init__(self, regions):
        self.regions = regions
        self.calls = 0

    def read_text(self, image):
        self.calls += 1
        return self.regions


class RaceNumberRecognizerTests(unittest.TestCase):

    def setUp(self):
        box = ((0, 0), (100, 0), (100, 40), (0, 40))
        self.regions = (
            OCRTextRegion("#46", 0.95, box),
            OCRTextRegion("BIKE 27", 0.85, box),
            OCRTextRegion("SPONSOR", 0.90, box),
        )
        self.adapter = FakeAdapter(self.regions)
        self.image = Image.new("RGB", (120, 80), "white")

    def test_extracts_race_number_candidates(self):
        recognizer = RaceNumberRecognizer(self.adapter)
        result = recognizer.recognize(self.image)

        self.assertEqual(
            [item.number for item in result.candidates],
            ["46", "27"],
        )

    def test_preserves_all_ocr_regions(self):
        result = RaceNumberRecognizer(
            self.adapter
        ).recognize(self.image)

        self.assertEqual(len(result.regions), 3)

    def test_applies_confidence_threshold(self):
        recognizer = RaceNumberRecognizer(
            self.adapter,
            min_confidence=0.90,
        )
        result = recognizer.recognize(self.image)

        self.assertEqual(
            [item.number for item in result.candidates],
            ["46"],
        )

    def test_calls_adapter_once(self):
        RaceNumberRecognizer(self.adapter).recognize(self.image)
        self.assertEqual(self.adapter.calls, 1)

    def test_returns_empty_candidates_when_no_number_exists(self):
        adapter = FakeAdapter((
            OCRTextRegion(
                "RACING TEAM",
                0.95,
                ((0, 0), (100, 0), (100, 40), (0, 40)),
            ),
        ))

        result = RaceNumberRecognizer(adapter).recognize(self.image)
        self.assertEqual(result.candidates, ())

    def test_rejects_invalid_image(self):
        recognizer = RaceNumberRecognizer(self.adapter)

        with self.assertRaises(TypeError):
            recognizer.recognize("not an image")


if __name__ == "__main__":
    unittest.main()
