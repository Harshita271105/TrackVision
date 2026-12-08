"""Tests for model-independent RT-DETR output conversion."""

from __future__ import annotations

import unittest

from src.detection.conversion import detections_from_postprocess
from src.detection.schemas import Detection


LABELS = {0: "person", 3: "motorbike"}


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class TestDetectionsFromPostprocess(unittest.TestCase):
    def test_converts_plain_lists(self):
        result = {
            "scores": [0.91, 0.82],
            "labels": [3, 0],
            "boxes": [[1, 2, 10, 12], [3, 4, 8, 9]],
        }
        detections = detections_from_postprocess(result, LABELS)
        self.assertEqual(
            detections,
            (
                Detection(3, "motorbike", 0.91, (1, 2, 10, 12)),
                Detection(0, "person", 0.82, (3, 4, 8, 9)),
            ),
        )

    def test_converts_tensor_like_objects(self):
        result = {
            "scores": FakeTensor([0.9]),
            "labels": FakeTensor([3]),
            "boxes": FakeTensor([[1.0, 2.0, 5.0, 7.0]]),
        }
        detections = detections_from_postprocess(result, LABELS)
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].label, "motorbike")

    def test_empty_result_returns_empty_tuple(self):
        result = {"scores": [], "labels": [], "boxes": []}
        self.assertEqual(detections_from_postprocess(result, LABELS), ())

    def test_preserves_input_order(self):
        result = {
            "scores": [0.2, 0.9, 0.5],
            "labels": [0, 3, 0],
            "boxes": [[0, 0, 1, 1], [1, 1, 2, 2], [2, 2, 3, 3]],
        }
        detections = detections_from_postprocess(result, LABELS)
        self.assertEqual([item.score for item in detections], [0.2, 0.9, 0.5])

    def test_mismatched_lengths_raise(self):
        result = {"scores": [0.9], "labels": [], "boxes": [[1, 2, 3, 4]]}
        with self.assertRaisesRegex(ValueError, "differ in length"):
            detections_from_postprocess(result, LABELS)

    def test_unknown_label_id_raises(self):
        result = {"scores": [0.9], "labels": [99], "boxes": [[1, 2, 3, 4]]}
        with self.assertRaisesRegex(ValueError, "not in the label map"):
            detections_from_postprocess(result, LABELS)

    def test_non_integer_label_id_is_rejected(self):
        result = {"scores": [0.9], "labels": [3.5], "boxes": [[1, 2, 3, 4]]}
        with self.assertRaisesRegex(TypeError, "integer class ID"):
            detections_from_postprocess(result, LABELS)

    def test_boolean_label_id_is_rejected(self):
        result = {"scores": [0.9], "labels": [True], "boxes": [[1, 2, 3, 4]]}
        with self.assertRaisesRegex(TypeError, "integer class ID"):
            detections_from_postprocess(result, LABELS)

    def test_box_with_wrong_number_of_values_raises(self):
        result = {"scores": [0.9], "labels": [3], "boxes": [[1, 2, 3]]}
        with self.assertRaisesRegex(ValueError, "four coordinates"):
            detections_from_postprocess(result, LABELS)

    def test_box_with_non_sequence_is_rejected(self):
        result = {"scores": [0.9], "labels": [3], "boxes": [None]}
        with self.assertRaisesRegex(TypeError, "sequence"):
            detections_from_postprocess(result, LABELS)

    def test_invalid_score_is_rejected_by_production_schema(self):
        result = {"scores": [1.5], "labels": [3], "boxes": [[1, 2, 3, 4]]}
        with self.assertRaises(ValueError):
            detections_from_postprocess(result, LABELS)

    def test_invalid_box_coordinates_are_rejected_by_schema(self):
        result = {"scores": [0.9], "labels": [3], "boxes": [[5, 2, 3, 4]]}
        with self.assertRaises(ValueError):
            detections_from_postprocess(result, LABELS)

    def test_missing_result_field_is_rejected(self):
        result = {"scores": [0.9], "labels": [3]}
        with self.assertRaisesRegex(ValueError, "missing fields"):
            detections_from_postprocess(result, LABELS)

    def test_unknown_result_field_is_rejected(self):
        result = {
            "scores": [0.9],
            "labels": [3],
            "boxes": [[1, 2, 3, 4]],
            "extra": [],
        }
        with self.assertRaisesRegex(ValueError, "unknown fields"):
            detections_from_postprocess(result, LABELS)

    def test_non_mapping_result_is_rejected(self):
        with self.assertRaises(TypeError):
            detections_from_postprocess([], LABELS)

    def test_non_mapping_label_map_is_rejected(self):
        result = {"scores": [], "labels": [], "boxes": []}
        with self.assertRaises(TypeError):
            detections_from_postprocess(result, [])

    def test_blank_label_name_is_rejected(self):
        result = {"scores": [0.9], "labels": [3], "boxes": [[1, 2, 3, 4]]}
        with self.assertRaisesRegex(ValueError, "non-empty string"):
            detections_from_postprocess(result, {3: " "})

    def test_bad_score_container_is_rejected(self):
        result = {"scores": 0.9, "labels": [3], "boxes": [[1, 2, 3, 4]]}
        with self.assertRaises(TypeError):
            detections_from_postprocess(result, LABELS)


if __name__ == "__main__":
    unittest.main()
