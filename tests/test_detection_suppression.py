
"""Tests for class-aware duplicate detection suppression."""

import unittest

from src.detection.schemas import Detection
from src.detection.suppression import (
    calculate_overlap,
    suppress_duplicate_detections,
)


def make_detection(label, score, box):
    return Detection(
        label_id=3 if label == "motorbike" else 0,
        label=label,
        score=score,
        box=box,
    )


class DetectionSuppressionTests(unittest.TestCase):

    def test_calculates_identical_box_overlap(self):
        first = make_detection("motorbike", 0.9, (0, 0, 100, 100))
        second = make_detection("motorbike", 0.8, (0, 0, 100, 100))

        metrics = calculate_overlap(first, second)

        self.assertAlmostEqual(metrics.iou, 1.0)
        self.assertAlmostEqual(metrics.ios, 1.0)

    def test_detects_contained_box_with_high_ios(self):
        first = make_detection("motorbike", 0.9, (0, 0, 100, 100))
        second = make_detection("motorbike", 0.8, (10, 10, 90, 90))

        metrics = calculate_overlap(first, second)

        self.assertAlmostEqual(metrics.ios, 1.0)
        self.assertLess(metrics.iou, 0.95)

    def test_suppresses_contained_lower_confidence_detection(self):
        detections = (
            make_detection("motorbike", 0.9, (0, 0, 100, 100)),
            make_detection("motorbike", 0.8, (10, 10, 90, 90)),
        )

        result = suppress_duplicate_detections(detections)

        self.assertEqual(result.kept_indices, (0,))
        self.assertEqual(result.suppressed_count, 1)
        self.assertEqual(
            result.suppressed[0].kept_detection_index, 0
        )

    def test_suppresses_high_iou_duplicate(self):
        detections = (
            make_detection("motorbike", 0.9, (0, 0, 100, 100)),
            make_detection("motorbike", 0.8, (2, 2, 98, 98)),
        )

        result = suppress_duplicate_detections(detections)

        self.assertEqual(result.kept_indices, (0,))

    def test_preserves_non_overlapping_motorbikes(self):
        detections = (
            make_detection("motorbike", 0.9, (0, 0, 40, 40)),
            make_detection("motorbike", 0.8, (60, 60, 100, 100)),
        )

        result = suppress_duplicate_detections(detections)

        self.assertEqual(result.kept_indices, (0, 1))
        self.assertEqual(result.suppressed_count, 0)

    def test_does_not_suppress_different_classes(self):
        detections = (
            make_detection("motorbike", 0.9, (0, 0, 100, 100)),
            make_detection("person", 0.8, (10, 10, 90, 90)),
        )

        result = suppress_duplicate_detections(
            detections,
            target_labels=("motorbike", "person"),
        )

        self.assertEqual(result.kept_indices, (0, 1))
        self.assertEqual(result.suppressed_count, 0)

    def test_preserves_detections_when_target_label_excludes_them(self):
        detections = (
            make_detection("motorbike", 0.9, (0, 0, 100, 100)),
            make_detection("motorbike", 0.8, (10, 10, 90, 90)),
        )

        result = suppress_duplicate_detections(
            detections,
            target_labels=("person",),
        )

        self.assertEqual(result.kept_indices, (0, 1))

    def test_higher_confidence_detection_wins_even_when_later(self):
        detections = (
            make_detection("motorbike", 0.7, (10, 10, 90, 90)),
            make_detection("motorbike", 0.9, (0, 0, 100, 100)),
        )

        result = suppress_duplicate_detections(detections)

        self.assertEqual(result.kept_indices, (1,))
        self.assertEqual(
            result.suppressed[0].kept_detection_index, 1
        )

    def test_equal_confidence_prefers_original_order(self):
        detections = (
            make_detection("motorbike", 0.9, (0, 0, 100, 100)),
            make_detection("motorbike", 0.9, (10, 10, 90, 90)),
        )

        result = suppress_duplicate_detections(detections)

        self.assertEqual(result.kept_indices, (0,))

    def test_preserves_original_order_of_kept_detections(self):
        detections = (
            make_detection("person", 0.8, (0, 0, 20, 20)),
            make_detection("motorbike", 0.9, (50, 50, 100, 100)),
            make_detection("motorbike", 0.8, (55, 55, 95, 95)),
        )

        result = suppress_duplicate_detections(detections)

        self.assertEqual(result.kept_indices, (0, 1))

    def test_does_not_modify_input_sequence(self):
        detections = [
            make_detection("motorbike", 0.9, (0, 0, 100, 100)),
            make_detection("motorbike", 0.8, (10, 10, 90, 90)),
        ]
        original = tuple(detections)

        suppress_duplicate_detections(detections)

        self.assertEqual(tuple(detections), original)

    def test_zero_area_boxes_are_not_treated_as_duplicates(self):
        detections = (
            make_detection("motorbike", 0.9, (10, 10, 10, 30)),
            make_detection("motorbike", 0.8, (10, 10, 10, 30)),
        )

        result = suppress_duplicate_detections(detections)

        self.assertEqual(result.kept_indices, (0, 1))

    def test_rejects_invalid_threshold(self):
        detections = (
            make_detection("motorbike", 0.9, (0, 0, 100, 100)),
        )

        with self.assertRaises(ValueError):
            suppress_duplicate_detections(
                detections,
                ios_threshold=1.5,
            )

    def test_rejects_invalid_detection_input(self):
        with self.assertRaises(TypeError):
            suppress_duplicate_detections(["not a detection"])

    def test_rejects_invalid_target_labels(self):
        detections = (
            make_detection("motorbike", 0.9, (0, 0, 100, 100)),
        )

        with self.assertRaises(ValueError):
            suppress_duplicate_detections(
                detections,
                target_labels=(),
            )


if __name__ == "__main__":
    unittest.main()
