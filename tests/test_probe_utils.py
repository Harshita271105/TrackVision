"""Unit tests for experiments/rtdetr_probe/probe_utils.py. No model is loaded."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "rtdetr_probe"))

from probe_utils import (  # noqa: E402
    Detection,
    count_by_label,
    filter_detections,
    format_detection_line,
    resolve_class_ids,
    scale_box,
)

LABEL_MAP = {0: "person", 1: "bicycle", 2: "car", 3: "motorbike"}


def make(label, score, box=(0.0, 0.0, 10.0, 10.0), label_id=0):
    return Detection(label_id=label_id, label=label, score=score, box=box)


SAMPLE = [
    make("person", 0.91),
    make("motorbike", 0.80, label_id=3),
    make("bicycle", 0.70, label_id=1),
    make("person", 0.20),
]


class TestDetection(unittest.TestCase):
    def test_width_and_height(self):
        d = make("person", 0.9, box=(10, 20, 110, 70))
        self.assertEqual(d.width, 100)
        self.assertEqual(d.height, 50)


class TestResolveClassIds(unittest.TestCase):
    def test_exact_names_resolve_to_ids(self):
        found, missing = resolve_class_ids(LABEL_MAP, ["person", "motorbike"])
        self.assertEqual(found, {"person": 0, "motorbike": 3})
        self.assertEqual(missing, {})

    def test_matching_is_case_insensitive(self):
        found, _ = resolve_class_ids(LABEL_MAP, ["Person", "MOTORBIKE"])
        self.assertEqual(found, {"Person": 0, "MOTORBIKE": 3})

    def test_missing_name_suggests_similar_label(self):
        found, missing = resolve_class_ids(LABEL_MAP, ["motorcycle"])
        self.assertEqual(found, {})
        self.assertIn("motorbike", missing["motorcycle"])

    def test_missing_name_without_similar_label_gives_empty_list(self):
        _, missing = resolve_class_ids(LABEL_MAP, ["zzzzzz"])
        self.assertEqual(missing, {"zzzzzz": []})

    def test_empty_wanted_list(self):
        self.assertEqual(resolve_class_ids(LABEL_MAP, []), ({}, {}))

    def test_found_and_missing_can_be_mixed(self):
        found, missing = resolve_class_ids(LABEL_MAP, ["person", "motorcycle"])
        self.assertEqual(found, {"person": 0})
        self.assertIn("motorcycle", missing)


class TestFilterDetections(unittest.TestCase):
    def test_keeps_only_allowed_labels_above_threshold(self):
        result = filter_detections(SAMPLE, ["person", "motorbike"], min_score=0.5)
        self.assertEqual(
            [(d.label, d.score) for d in result],
            [("person", 0.91), ("motorbike", 0.80)],
        )

    def test_label_matching_is_case_insensitive(self):
        result = filter_detections(SAMPLE, ["PERSON"], min_score=0.5)
        self.assertEqual([d.label for d in result], ["person"])

    def test_none_allowed_labels_keeps_every_class(self):
        result = filter_detections(SAMPLE, None, min_score=0.5)
        self.assertEqual(len(result), 3)

    def test_empty_allowed_labels_keeps_nothing(self):
        self.assertEqual(filter_detections(SAMPLE, [], min_score=0.0), [])

    def test_threshold_is_inclusive(self):
        result = filter_detections([make("person", 0.5)], ["person"], min_score=0.5)
        self.assertEqual(len(result), 1)

    def test_equal_scores_keep_input_order(self):
        a = make("person", 0.5, box=(1, 1, 2, 2))
        b = make("person", 0.5, box=(3, 3, 4, 4))
        self.assertEqual(filter_detections([a, b], ["person"], 0.0), [a, b])

    def test_invalid_threshold_raises(self):
        for bad in (-0.1, 1.1, float("nan")):
            with self.subTest(min_score=bad):
                with self.assertRaises(ValueError):
                    filter_detections(SAMPLE, None, min_score=bad)

    def test_input_list_is_not_modified(self):
        original = list(SAMPLE)
        filter_detections(SAMPLE, ["person"], min_score=0.5)
        self.assertEqual(SAMPLE, original)


class TestCountByLabel(unittest.TestCase):
    def test_counts_and_order(self):
        counts = count_by_label(SAMPLE)
        self.assertEqual(
            list(counts.items()),
            [("person", 2), ("bicycle", 1), ("motorbike", 1)],
        )

    def test_empty_input(self):
        self.assertEqual(count_by_label([]), {})


class TestFormatDetectionLine(unittest.TestCase):
    def test_contains_label_score_box_and_size(self):
        line = format_detection_line(make("person", 0.9123, box=(10.0, 20.0, 110.5, 70.0)))
        self.assertIn("person", line)
        self.assertIn("score=0.912", line)
        self.assertIn("box=[10.0, 20.0, 110.5, 70.0]", line)
        self.assertIn("size=100.5x50.0px", line)

    def test_score_is_rounded_to_three_decimals(self):
        self.assertIn("score=1.000", format_detection_line(make("person", 0.9996)))


class TestScaleBox(unittest.TestCase):
    def test_uniform_scale(self):
        self.assertEqual(scale_box((10, 20, 30, 40), 2), (20.0, 40.0, 60.0, 80.0))

    def test_separate_x_and_y_scales(self):
        self.assertEqual(scale_box((10, 20, 30, 40), 2, 3), (20.0, 60.0, 60.0, 120.0))

    def test_scale_of_one_is_identity(self):
        self.assertEqual(scale_box((1.5, 2.5, 3.5, 4.5), 1), (1.5, 2.5, 3.5, 4.5))

    def test_scale_down(self):
        self.assertEqual(scale_box((100, 200, 300, 400), 0.5), (50.0, 100.0, 150.0, 200.0))

    def test_invalid_scale_raises(self):
        for bad in (0, -1, float("nan"), float("inf")):
            with self.subTest(scale=bad):
                with self.assertRaises(ValueError):
                    scale_box((1, 2, 3, 4), bad)
                with self.assertRaises(ValueError):
                    scale_box((1, 2, 3, 4), 1, bad)

    def test_result_is_tuple_of_floats(self):
        result = scale_box((1, 2, 3, 4), 2)
        self.assertIsInstance(result, tuple)
        self.assertTrue(all(isinstance(v, float) for v in result))


if __name__ == "__main__":
    unittest.main()