
"""Tests for the EasyOCR adapter."""

import unittest

import numpy as np
from PIL import Image

from src.ocr.adapter import EasyOCRAdapter
from src.ocr.schemas import OCRTextRegion


class FakeReader:
    def __init__(self, results):
        self.results = results
        self.calls = 0
        self.last_image = None

    def readtext(self, image):
        self.calls += 1
        self.last_image = image
        return self.results


class EasyOCRAdapterTests(unittest.TestCase):

    def setUp(self):
        self.box = (
            (0, 0), (100, 0), (100, 40), (0, 40)
        )
        self.image = Image.new("RGB", (120, 80), "white")
        self.reader = FakeReader([
            (self.box, "46", 0.95),
            (self.box, "#27", 0.88),
        ])
        self.adapter = EasyOCRAdapter(reader=self.reader)

    def test_returns_ocr_text_regions(self):
        results = self.adapter.read_text(self.image)

        self.assertEqual(len(results), 2)
        self.assertIsInstance(results[0], OCRTextRegion)
        self.assertEqual(results[0].text, "46")

    def test_preserves_confidence(self):
        results = self.adapter.read_text(self.image)
        self.assertAlmostEqual(results[0].confidence, 0.95)

    def test_converts_input_to_rgb_array(self):
        self.adapter.read_text(Image.new("L", (50, 50)))

        self.assertIsInstance(self.reader.last_image, np.ndarray)
        self.assertEqual(self.reader.last_image.shape, (50, 50, 3))

    def test_reader_called_once(self):
        self.adapter.read_text(self.image)
        self.assertEqual(self.reader.calls, 1)

    def test_empty_results(self):
        adapter = EasyOCRAdapter(reader=FakeReader([]))
        self.assertEqual(adapter.read_text(self.image), ())

    def test_rejects_non_pil_input(self):
        with self.assertRaises(TypeError):
            self.adapter.read_text("not an image")

    def test_rejects_invalid_result_format(self):
        adapter = EasyOCRAdapter(reader=FakeReader([("invalid",)]))

        with self.assertRaises(ValueError):
            adapter.read_text(self.image)

    def test_rejects_reader_and_factory_together(self):
        with self.assertRaises(ValueError):
            EasyOCRAdapter(
                reader=self.reader,
                reader_factory=lambda *args, **kwargs: self.reader,
            )

    def test_reader_factory_is_lazy_and_cpu_only(self):
        calls = []

        def factory(languages, **kwargs):
            calls.append((languages, kwargs))
            return self.reader

        adapter = EasyOCRAdapter(reader_factory=factory)

        self.assertEqual(calls, [])
        adapter.read_text(self.image)

        self.assertEqual(len(calls), 1)
        self.assertFalse(calls[0][1]["gpu"])
        self.assertFalse(calls[0][1]["download_enabled"])

    def test_reader_is_initialized_only_once(self):
        calls = []

        def factory(languages, **kwargs):
            calls.append(1)
            return self.reader

        adapter = EasyOCRAdapter(reader_factory=factory)
        adapter.read_text(self.image)
        adapter.read_text(self.image)

        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
