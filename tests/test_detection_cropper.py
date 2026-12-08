"""Tests for model-independent production detection cropping."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.detection.cropper import CropConfig, clamp_box, crop_detections
from src.detection.schemas import Detection, ImageDetectionRecord


IMAGE_ID = "a" * 64


def make_record(detections: tuple[Detection, ...]) -> ImageDetectionRecord:
    return ImageDetectionRecord(
        image_id=IMAGE_ID,
        source_path="race/photo.jpg",
        model_id="test-model",
        confidence_threshold=0.3,
        detections=detections,
        image_width=20,
        image_height=12,
        exif_orientation=1,
        status="ok",
        error=None,
    )


class TestCropConfig(unittest.TestCase):
    def test_defaults(self) -> None:
        config = CropConfig()
        self.assertEqual(config.padding_pixels, 0.0)
        self.assertEqual(config.jpeg_quality, 90)

    def test_accepts_fractional_padding(self) -> None:
        self.assertEqual(CropConfig(padding_pixels=2.5).padding_pixels, 2.5)

    def test_rejects_negative_padding(self) -> None:
        with self.assertRaises(ValueError):
            CropConfig(padding_pixels=-1)

    def test_rejects_non_finite_padding(self) -> None:
        with self.assertRaises(ValueError):
            CropConfig(padding_pixels=float("nan"))

    def test_rejects_boolean_padding(self) -> None:
        with self.assertRaises(TypeError):
            CropConfig(padding_pixels=True)

    def test_rejects_invalid_quality(self) -> None:
        for quality in (0, 96):
            with self.subTest(quality=quality):
                with self.assertRaises(ValueError):
                    CropConfig(jpeg_quality=quality)

    def test_rejects_boolean_quality(self) -> None:
        with self.assertRaises(TypeError):
            CropConfig(jpeg_quality=True)


class TestClampBox(unittest.TestCase):
    def test_normal_box(self) -> None:
        self.assertEqual(
            clamp_box((2, 3, 10, 9), (20, 12)),
            (2, 3, 10, 9),
        )

    def test_fractional_coordinates_round_outward(self) -> None:
        self.assertEqual(
            clamp_box((2.2, 3.7, 9.1, 8.01), (20, 12)),
            (2, 3, 10, 9),
        )

    def test_negative_edges_are_clamped(self) -> None:
        self.assertEqual(
            clamp_box((-3, -2, 5, 6), (20, 12)),
            (0, 0, 5, 6),
        )

    def test_right_and_bottom_edges_are_clamped(self) -> None:
        self.assertEqual(
            clamp_box((15, 8, 25, 20), (20, 12)),
            (15, 8, 20, 12),
        )

    def test_padding_expands_box(self) -> None:
        self.assertEqual(
            clamp_box((4, 4, 8, 8), (20, 12), padding_pixels=2),
            (2, 2, 10, 10),
        )

    def test_padding_is_clamped_to_image(self) -> None:
        self.assertEqual(
            clamp_box((1, 1, 4, 4), (20, 12), padding_pixels=5),
            (0, 0, 9, 9),
        )

    def test_zero_width_box_is_skipped(self) -> None:
        self.assertIsNone(clamp_box((4, 2, 4, 8), (20, 12)))

    def test_zero_height_box_is_skipped(self) -> None:
        self.assertIsNone(clamp_box((2, 4, 8, 4), (20, 12)))

    def test_box_wholly_left_of_image_is_skipped(self) -> None:
        self.assertIsNone(clamp_box((-8, 2, -1, 8), (20, 12)))

    def test_box_wholly_below_image_is_skipped(self) -> None:
        self.assertIsNone(clamp_box((2, 15, 8, 20), (20, 12)))

    def test_reversed_coordinates_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            clamp_box((5, 2, 4, 8), (20, 12))

    def test_wrong_coordinate_count_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            clamp_box((1, 2, 3), (20, 12))

    def test_non_finite_coordinate_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            clamp_box((1, 2, float("inf"), 8), (20, 12))

    def test_boolean_coordinate_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            clamp_box((True, 2, 8, 9), (20, 12))

    def test_invalid_image_dimensions_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            clamp_box((1, 1, 5, 5), (0, 12))

    def test_negative_padding_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            clamp_box((1, 1, 5, 5), (20, 12), padding_pixels=-1)


class TestCropDetections(unittest.TestCase):
    def test_saves_crop_with_expected_dimensions(self) -> None:
        detection = Detection(3, "motorbike", 0.9, (2, 3, 10, 9))
        record = make_record((detection,))
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Image.new("RGB", (20, 12), "red")
            results = crop_detections(source, record, temp_dir)
            self.assertEqual(len(results), 1)
            result = results[0]
            self.assertTrue(result.path.is_file())
            self.assertEqual(result.box, (2, 3, 10, 9))
            self.assertEqual(result.detection_index, 0)
            with Image.open(result.path) as saved:
                self.assertEqual(saved.format, "JPEG")
                self.assertEqual(saved.mode, "RGB")
                self.assertEqual(saved.size, (8, 6))
            self.assertEqual(source.size, (20, 12))

    def test_converts_rgba_crop_to_rgb(self) -> None:
        record = make_record((Detection(0, "person", 0.8, (1, 1, 5, 5)),))
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Image.new("RGBA", (20, 12), (255, 0, 0, 100))
            result = crop_detections(source, record, temp_dir)[0]
            with Image.open(result.path) as saved:
                self.assertEqual(saved.mode, "RGB")

    def test_uses_deterministic_directory_and_filename(self) -> None:
        record = make_record((Detection(3, "Motor Bike", 0.8, (1, 1, 5, 5)),))
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Image.new("RGB", (20, 12))
            result = crop_detections(source, record, temp_dir)[0]
            self.assertEqual(result.path.parent.name, IMAGE_ID)
            self.assertEqual(
                result.path.name,
                f"{IMAGE_ID}_det-0000_motor-bike.jpg",
            )

    def test_keeps_original_detection_indices_when_invalid_box_is_skipped(self) -> None:
        detections = (
            Detection(0, "person", 0.8, (1, 1, 1, 5)),
            Detection(3, "motorbike", 0.9, (2, 2, 8, 8)),
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            results = crop_detections(
                Image.new("RGB", (20, 12)),
                make_record(detections),
                temp_dir,
            )
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].detection_index, 1)
            self.assertIn("det-0001", results[0].path.name)

    def test_no_detections_creates_no_output_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            results = crop_detections(
                Image.new("RGB", (20, 12)),
                make_record(()),
                output_dir,
            )
            self.assertEqual(results, ())
            self.assertEqual(list(output_dir.iterdir()), [])

    def test_all_invalid_boxes_create_no_output_directory(self) -> None:
        record = make_record((Detection(0, "person", 0.8, (2, 2, 2, 8)),))
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            results = crop_detections(
                Image.new("RGB", (20, 12)),
                record,
                output_dir,
            )
            self.assertEqual(results, ())
            self.assertEqual(list(output_dir.iterdir()), [])

    def test_error_record_is_rejected(self) -> None:
        record = ImageDetectionRecord(
            image_id=IMAGE_ID,
            source_path="race/broken.jpg",
            model_id="test-model",
            confidence_threshold=0.3,
            detections=(),
            image_width=None,
            image_height=None,
            exif_orientation=None,
            status="error",
            error="cannot decode",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(ValueError):
                crop_detections(Image.new("RGB", (20, 12)), record, temp_dir)

    def test_wrong_image_type_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(TypeError):
                crop_detections("not an image", make_record(()), temp_dir)  # type: ignore[arg-type]

    def test_wrong_record_type_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(TypeError):
                crop_detections(Image.new("RGB", (20, 12)), object(), temp_dir)  # type: ignore[arg-type]

    def test_wrong_config_type_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(TypeError):
                crop_detections(
                    Image.new("RGB", (20, 12)),
                    make_record(()),
                    temp_dir,
                    config=object(),  # type: ignore[arg-type]
                )


if __name__ == "__main__":
    unittest.main()
