"""Unit tests for experiments/rtdetr_probe/probe_convert.py. No model, no torch."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "rtdetr_probe"))

from probe_convert import detections_from_postprocess  # noqa: E402

ID2LABEL = {0: "person", 1: "bicycle", 3: "motorbike"}


class FakeTensor:
    """Stands in for a torch tensor: all the converter needs is .tolist()."""

    def __init__(self, data):
        self._data = data

    def tolist(self):
        return self._data


class TestDetectionsFromPostprocess(unittest.TestCase):
    def test_converts_plain_lists(self):
        result = {
            "scores": [0.9, 0.5],
            "labels": [0, 3],
            "boxes": [[10, 20, 30, 40], [50, 60, 70, 80]],
        }
        dets = detections_from_postprocess(result, ID2LABEL)
        self.assertEqual(len(dets), 2)
        self.assertEqual(dets[0].box, (10.0, 20.0, 30.0, 40.0))
        self.assertEqual(dets[1].score, 0.5)

    def test_converts_tensor_like_objects(self):
        result = {
            "scores": FakeTensor([0.75]),
            "labels": FakeTensor([3]),
            "boxes": FakeTensor([[1.5, 2.5, 3.5, 4.5]]),
        }
        dets = detections_from_postprocess(result, ID2LABEL)
        self.assertEqual(
            (dets[0].label, dets[0].score, dets[0].box),
            ("motorbike", 0.75, (1.5, 2.5, 3.5, 4.5)),
        )

    def test_label_ids_are_mapped_to_names(self):
        result = {"scores": [0.9, 0.8], "labels": [1, 0], "boxes": [[0, 0, 1, 1]] * 2}
        dets = detections_from_postprocess(result, ID2LABEL)
        self.assertEqual([(d.label_id, d.label) for d in dets], [(1, "bicycle"), (0, "person")])

    def test_unknown_label_id_raises(self):
        result = {"scores": [0.9], "labels": [99], "boxes": [[0, 0, 1, 1]]}
        with self.assertRaises(ValueError):
            detections_from_postprocess(result, ID2LABEL)

    def test_empty_result_gives_empty_list(self):
        result = {"scores": FakeTensor([]), "labels": FakeTensor([]), "boxes": FakeTensor([])}
        self.assertEqual(detections_from_postprocess(result, ID2LABEL), [])

    def test_mismatched_lengths_raise(self):
        result = {"scores": [0.9, 0.8], "labels": [0], "boxes": [[0, 0, 1, 1]]}
        with self.assertRaises(ValueError):
            detections_from_postprocess(result, ID2LABEL)

    def test_box_with_wrong_number_of_values_raises(self):
        result = {"scores": [0.9], "labels": [0], "boxes": [[0, 0, 1]]}
        with self.assertRaises(ValueError):
            detections_from_postprocess(result, ID2LABEL)

    def test_values_are_plain_python_types(self):
        result = {"scores": [1], "labels": [0], "boxes": [[0, 1, 2, 3]]}
        d = detections_from_postprocess(result, ID2LABEL)[0]
        self.assertIsInstance(d.label_id, int)
        self.assertIsInstance(d.score, float)
        self.assertIsInstance(d.box, tuple)
        self.assertTrue(all(isinstance(v, float) for v in d.box))

    def test_input_order_is_preserved(self):
        result = {
            "scores": [0.2, 0.9, 0.5],
            "labels": [0, 0, 0],
            "boxes": [[0, 0, 1, 1], [2, 2, 3, 3], [4, 4, 5, 5]],
        }
        dets = detections_from_postprocess(result, ID2LABEL)
        self.assertEqual([d.score for d in dets], [0.2, 0.9, 0.5])


if __name__ == "__main__":
    unittest.main()