from __future__ import annotations

import json
import unittest

from src.detection.schemas import Detection, ImageDetectionRecord


VALID_IMAGE_ID = "a" * 64


def make_detection(**overrides):
    values = {
        "label_id": 3,
        "label": "motorbike",
        "score": 0.875,
        "box": (10, 20, 110, 90),
    }
    values.update(overrides)
    return Detection(**values)


def make_record(**overrides):
    values = {
        "image_id": VALID_IMAGE_ID,
        "source_path": "race/day1/photo.jpg",
        "model_id": "PekingU/rtdetr_r18vd",
        "confidence_threshold": 0.3,
        "detections": (make_detection(),),
        "image_width": 1920,
        "image_height": 1080,
        "exif_orientation": 1,
        "status": "ok",
        "error": None,
    }
    values.update(overrides)
    return ImageDetectionRecord(**values)


class DetectionTests(unittest.TestCase):
    def test_valid_detection_preserves_fields(self):
        detection = make_detection()
        self.assertEqual(detection.label_id, 3)
        self.assertEqual(detection.label, "motorbike")
        self.assertEqual(detection.score, 0.875)
        self.assertEqual(detection.box, (10.0, 20.0, 110.0, 90.0))

    def test_width_and_height_match_existing_probe_interface(self):
        detection = make_detection()
        self.assertEqual(detection.width, 100.0)
        self.assertEqual(detection.height, 70.0)

    def test_detection_is_immutable(self):
        detection = make_detection()
        with self.assertRaises(AttributeError):
            detection.score = 0.5

    def test_integer_coordinates_are_normalized_to_float(self):
        self.assertEqual(make_detection().box, (10.0, 20.0, 110.0, 90.0))

    def test_zero_area_box_is_representable(self):
        detection = make_detection(box=(5, 5, 5, 5))
        self.assertEqual(detection.width, 0.0)
        self.assertEqual(detection.height, 0.0)

    def test_box_outside_image_bounds_is_allowed(self):
        self.assertEqual(make_detection(box=(-5, -2, 120, 100)).box, (-5.0, -2.0, 120.0, 100.0))

    def test_negative_label_id_is_rejected(self):
        with self.assertRaises(ValueError):
            make_detection(label_id=-1)

    def test_boolean_label_id_is_rejected(self):
        with self.assertRaises(ValueError):
            make_detection(label_id=True)

    def test_non_integer_label_id_is_rejected(self):
        with self.assertRaises(ValueError):
            make_detection(label_id=1.5)

    def test_empty_label_is_rejected(self):
        for label in ("", "   "):
            with self.subTest(label=label), self.assertRaises(ValueError):
                make_detection(label=label)

    def test_score_outside_unit_interval_is_rejected(self):
        for score in (-0.01, 1.01):
            with self.subTest(score=score), self.assertRaises(ValueError):
                make_detection(score=score)

    def test_non_finite_scores_are_rejected(self):
        for score in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(score=score), self.assertRaises(ValueError):
                make_detection(score=score)

    def test_non_numeric_score_is_rejected(self):
        with self.assertRaises(TypeError):
            make_detection(score="0.5")

    def test_box_requires_four_coordinates(self):
        for box in ((1, 2, 3), (1, 2, 3, 4, 5), ()):
            with self.subTest(box=box), self.assertRaises(ValueError):
                make_detection(box=box)

    def test_box_requires_numeric_finite_coordinates(self):
        for box in ((0, 0, "x", 1), (0, 0, float("nan"), 1), (0, 0, float("inf"), 1)):
            with self.subTest(box=box), self.assertRaises((TypeError, ValueError)):
                make_detection(box=box)

    def test_inverted_box_is_rejected(self):
        for box in ((5, 0, 4, 10), (0, 5, 10, 4)):
            with self.subTest(box=box), self.assertRaises(ValueError):
                make_detection(box=box)

    def test_to_dict_is_json_compatible(self):
        detection = make_detection()
        encoded = json.dumps(detection.to_dict())
        self.assertIsInstance(encoded, str)
        self.assertEqual(detection.to_dict()["box"], [10.0, 20.0, 110.0, 90.0])

    def test_from_dict_round_trip(self):
        detection = make_detection()
        self.assertEqual(Detection.from_dict(detection.to_dict()), detection)

    def test_from_dict_rejects_missing_fields(self):
        with self.assertRaises(ValueError):
            Detection.from_dict({"label_id": 1, "label": "person", "score": 0.9})

    def test_from_dict_rejects_unknown_fields(self):
        values = make_detection().to_dict()
        values["unexpected"] = 1
        with self.assertRaises(ValueError):
            Detection.from_dict(values)

    def test_from_dict_requires_mapping(self):
        with self.assertRaises(TypeError):
            Detection.from_dict([])


class ImageDetectionRecordTests(unittest.TestCase):
    def test_valid_record_preserves_metadata(self):
        record = make_record()
        self.assertEqual(record.image_id, VALID_IMAGE_ID)
        self.assertEqual(record.source_path, "race/day1/photo.jpg")
        self.assertEqual(record.image_width, 1920)
        self.assertEqual(record.image_height, 1080)
        self.assertEqual(record.status, "ok")

    def test_source_path_is_normalized_to_posix(self):
        record = make_record(source_path=r"race\day1\photo.jpg")
        self.assertEqual(record.source_path, "race/day1/photo.jpg")

    def test_detections_are_stored_as_immutable_tuple(self):
        record = make_record(detections=[make_detection()])
        self.assertIsInstance(record.detections, tuple)

    def test_successful_empty_detection_list_is_valid(self):
        record = make_record(detections=())
        self.assertEqual(record.detections, ())

    def test_sha256_image_id_is_required(self):
        for image_id in ("short", "A" * 64, "g" * 64):
            with self.subTest(image_id=image_id), self.assertRaises(ValueError):
                make_record(image_id=image_id)

    def test_absolute_source_path_is_rejected(self):
        with self.assertRaises(ValueError):
            make_record(source_path=r"C:\data\photo.jpg")

    def test_parent_traversal_source_path_is_rejected(self):
        with self.assertRaises(ValueError):
            make_record(source_path="../photo.jpg")

    def test_model_id_must_be_non_empty(self):
        with self.assertRaises(ValueError):
            make_record(model_id=" ")

    def test_confidence_threshold_must_be_between_zero_and_one(self):
        for threshold in (-0.1, 1.1):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                make_record(confidence_threshold=threshold)

    def test_dimensions_must_both_be_present_or_absent(self):
        with self.assertRaises(ValueError):
            make_record(image_width=100, image_height=None)

    def test_dimensions_must_be_positive_integers(self):
        for width, height in ((0, 10), (10, -1), (10.5, 10), (True, 10)):
            with self.subTest(width=width, height=height), self.assertRaises(ValueError):
                make_record(image_width=width, image_height=height)

    def test_exif_orientation_must_be_between_one_and_eight(self):
        for orientation in (0, 9, -1, 1.5):
            with self.subTest(orientation=orientation), self.assertRaises(ValueError):
                make_record(exif_orientation=orientation)

    def test_success_record_requires_dimensions(self):
        with self.assertRaises(ValueError):
            make_record(image_width=None, image_height=None)

    def test_error_record_can_have_unknown_image_metadata(self):
        record = make_record(
            image_width=None,
            image_height=None,
            exif_orientation=None,
            detections=(),
            status="error",
            error="image decode failed",
        )
        self.assertEqual(record.status, "error")
        self.assertIsNone(record.image_width)

    def test_error_record_requires_message(self):
        with self.assertRaises(ValueError):
            make_record(status="error", error=None, detections=())

    def test_error_record_cannot_contain_detections(self):
        with self.assertRaises(ValueError):
            make_record(status="error", error="failed", detections=(make_detection(),))

    def test_success_record_cannot_contain_error(self):
        with self.assertRaises(ValueError):
            make_record(error="unexpected")

    def test_unknown_status_is_rejected(self):
        with self.assertRaises(ValueError):
            make_record(status="pending")

    def test_to_dict_is_json_compatible(self):
        record = make_record()
        parsed = json.loads(json.dumps(record.to_dict()))
        self.assertEqual(parsed["source_path"], "race/day1/photo.jpg")
        self.assertEqual(parsed["detections"][0]["label"], "motorbike")

    def test_from_dict_round_trip(self):
        record = make_record()
        self.assertEqual(ImageDetectionRecord.from_dict(record.to_dict()), record)

    def test_error_record_round_trip(self):
        record = make_record(
            image_width=None,
            image_height=None,
            exif_orientation=None,
            detections=(),
            status="error",
            error="cannot decode image",
        )
        self.assertEqual(ImageDetectionRecord.from_dict(record.to_dict()), record)

    def test_from_dict_rejects_missing_fields(self):
        with self.assertRaises(ValueError):
            ImageDetectionRecord.from_dict({"image_id": VALID_IMAGE_ID})

    def test_from_dict_rejects_unknown_fields(self):
        values = make_record().to_dict()
        values["other"] = "value"
        with self.assertRaises(ValueError):
            ImageDetectionRecord.from_dict(values)

    def test_from_dict_requires_list_of_detection_dicts(self):
        values = make_record().to_dict()
        values["detections"] = "not-a-list"
        with self.assertRaises(TypeError):
            ImageDetectionRecord.from_dict(values)


if __name__ == "__main__":
    unittest.main()
