"""Unit tests for the production RT-DETR inference adapter."""

from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import patch

from PIL import Image

from src.detection.adapter import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MODEL_ID,
    RTDetrDetector,
)
from src.detection.schemas import Detection


class FakeInferenceContext:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False


class FakeTorch:
    @staticmethod
    def inference_mode():
        return FakeInferenceContext()

    @staticmethod
    def tensor(value):
        return value


class FakeModel:
    def __init__(self, labels=None):
        self.config = types.SimpleNamespace(
            id2label=labels if labels is not None else {0: "person", 3: "motorbike"}
        )
        self.eval_called = False
        self.calls = []

    def eval(self):
        self.eval_called = True
        return self

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return "fake-model-output"


class FakeProcessor:
    def __init__(self, results=None):
        self.results = results if results is not None else [
            {
                "scores": [0.91],
                "labels": [3],
                "boxes": [[2.0, 3.0, 18.0, 10.0]],
            }
        ]
        self.calls = []
        self.postprocess_calls = []

    def __call__(self, *, images, return_tensors):
        self.calls.append((images, return_tensors, images.size, images.mode))
        return {"pixel_values": "fake-pixel-values"}

    def post_process_object_detection(self, outputs, *, threshold, target_sizes):
        self.postprocess_calls.append((outputs, threshold, target_sizes))
        return self.results


class TestAdapterConstruction(unittest.TestCase):
    def test_default_constants(self):
        self.assertEqual(DEFAULT_MODEL_ID, "PekingU/rtdetr_r18vd")
        self.assertEqual(DEFAULT_CONFIDENCE_THRESHOLD, 0.3)

    def test_constructor_sets_eval_mode(self):
        model = FakeModel()
        detector = RTDetrDetector(
            processor=FakeProcessor(),
            model=model,
            torch_module=FakeTorch,
        )
        self.assertTrue(model.eval_called)
        self.assertEqual(detector.id2label, {0: "person", 3: "motorbike"})

    def test_rejects_blank_model_id(self):
        with self.assertRaises(ValueError):
            RTDetrDetector(
                processor=FakeProcessor(),
                model=FakeModel(),
                model_id=" ",
                torch_module=FakeTorch,
            )

    def test_rejects_missing_processor(self):
        with self.assertRaises(TypeError):
            RTDetrDetector(processor=None, model=FakeModel(), torch_module=FakeTorch)

    def test_rejects_missing_model(self):
        with self.assertRaises(TypeError):
            RTDetrDetector(processor=FakeProcessor(), model=None, torch_module=FakeTorch)

    def test_rejects_invalid_threshold_type(self):
        with self.assertRaises(TypeError):
            RTDetrDetector(
                processor=FakeProcessor(),
                model=FakeModel(),
                confidence_threshold=True,
                torch_module=FakeTorch,
            )

    def test_rejects_threshold_out_of_range(self):
        for threshold in (-0.1, 1.1):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                RTDetrDetector(
                    processor=FakeProcessor(),
                    model=FakeModel(),
                    confidence_threshold=threshold,
                    torch_module=FakeTorch,
                )

    def test_rejects_non_finite_threshold(self):
        with self.assertRaises(ValueError):
            RTDetrDetector(
                processor=FakeProcessor(),
                model=FakeModel(),
                confidence_threshold=float("nan"),
                torch_module=FakeTorch,
            )

    def test_rejects_empty_label_map(self):
        with self.assertRaises(ValueError):
            RTDetrDetector(
                processor=FakeProcessor(),
                model=FakeModel({}),
                torch_module=FakeTorch,
            )

    def test_rejects_invalid_label_name(self):
        with self.assertRaises(ValueError):
            RTDetrDetector(
                processor=FakeProcessor(),
                model=FakeModel({3: " "}),
                torch_module=FakeTorch,
            )


class TestDetect(unittest.TestCase):
    def make_detector(self, results=None):
        processor = FakeProcessor(results)
        model = FakeModel()
        detector = RTDetrDetector(
            processor=processor,
            model=model,
            confidence_threshold=0.25,
            torch_module=FakeTorch,
        )
        return detector, processor, model

    def test_returns_production_detection(self):
        detector, _, _ = self.make_detector()
        with Image.new("RGB", (20, 12)) as image:
            detections = detector.detect(image)
        self.assertEqual(
            detections,
            (Detection(3, "motorbike", 0.91, (2, 3, 18, 10)),),
        )

    def test_processor_receives_rgb_image(self):
        detector, processor, _ = self.make_detector()
        with Image.new("RGBA", (20, 12), (255, 0, 0, 100)) as image:
            detector.detect(image)
        self.assertEqual(processor.calls[0][1:], ("pt", (20, 12), "RGB"))

    def test_postprocessor_receives_oriented_height_width(self):
        detector, processor, _ = self.make_detector()
        with Image.new("RGB", (20, 12)) as image:
            detector.detect(image)
        _, threshold, target_sizes = processor.postprocess_calls[0]
        self.assertEqual(threshold, 0.25)
        self.assertEqual(target_sizes, [[12, 20]])

    def test_model_receives_pixel_values(self):
        detector, _, model = self.make_detector()
        with Image.new("RGB", (20, 12)) as image:
            detector.detect(image)
        self.assertEqual(model.calls, [{"pixel_values": "fake-pixel-values"}])

    def test_empty_detections_return_empty_tuple(self):
        detector, _, _ = self.make_detector(
            [{"scores": [], "labels": [], "boxes": []}]
        )
        with Image.new("RGB", (20, 12)) as image:
            self.assertEqual(detector.detect(image), ())

    def test_rejects_non_pillow_image(self):
        detector, _, _ = self.make_detector()
        with self.assertRaises(TypeError):
            detector.detect("not an image")

    def test_rejects_processor_output_without_pixel_values(self):
        detector, _, _ = self.make_detector()
        detector.processor = lambda **kwargs: {}
        with Image.new("RGB", (20, 12)) as image, self.assertRaisesRegex(
            ValueError, "pixel_values"
        ):
            detector.detect(image)

    def test_rejects_multiple_postprocess_results(self):
        detector, _, _ = self.make_detector([
            {"scores": [], "labels": [], "boxes": []},
            {"scores": [], "labels": [], "boxes": []},
        ])
        with Image.new("RGB", (20, 12)) as image, self.assertRaisesRegex(
            ValueError, "expected one"
        ):
            detector.detect(image)

    def test_does_not_close_caller_image(self):
        detector, _, _ = self.make_detector()
        image = Image.new("RGB", (20, 12))
        try:
            detector.detect(image)
            self.assertEqual(image.size, (20, 12))
            image.getpixel((0, 0))
        finally:
            image.close()


class TestFromPretrained(unittest.TestCase):
    def test_loads_processor_and_model_local_only_by_default(self):
        calls = []
        processor = FakeProcessor()
        model = FakeModel()

        class FakeProcessorClass:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                calls.append(("processor", model_id, kwargs))
                return processor

        class FakeModelClass:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                calls.append(("model", model_id, kwargs))
                return model

        fake_transformers = types.SimpleNamespace(
            RTDetrImageProcessor=FakeProcessorClass,
            RTDetrForObjectDetection=FakeModelClass,
        )
        with patch.dict(sys.modules, {
            "torch": FakeTorch,
            "transformers": fake_transformers,
        }):
            detector = RTDetrDetector.from_pretrained()

        self.assertIs(detector.processor, processor)
        self.assertIs(detector.model, model)
        self.assertEqual(
            calls,
            [
                ("processor", DEFAULT_MODEL_ID, {"local_files_only": True}),
                ("model", DEFAULT_MODEL_ID, {"local_files_only": True}),
            ],
        )

    def test_network_access_requires_explicit_opt_in(self):
        calls = []

        class FakeProcessorClass:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                calls.append(kwargs)
                return FakeProcessor()

        class FakeModelClass:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                calls.append(kwargs)
                return FakeModel()

        fake_transformers = types.SimpleNamespace(
            RTDetrImageProcessor=FakeProcessorClass,
            RTDetrForObjectDetection=FakeModelClass,
        )
        with patch.dict(sys.modules, {
            "torch": FakeTorch,
            "transformers": fake_transformers,
        }):
            RTDetrDetector.from_pretrained(local_files_only=False)

        self.assertEqual(calls, [
            {"local_files_only": False},
            {"local_files_only": False},
        ])

    def test_rejects_non_boolean_local_files_only(self):
        with self.assertRaises(TypeError):
            RTDetrDetector.from_pretrained(local_files_only=1)


if __name__ == "__main__":
    unittest.main()
