"""Unit tests for experiments/rtdetr_probe/probe_stats.py (standard library only)."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "rtdetr_probe"))

from probe_stats import (  # noqa: E402
    Summary,
    build_stage_report,
    format_stats_table,
    summarize,
)


class TestSummarize(unittest.TestCase):
    def test_known_values(self):
        s = summarize([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(s.n, 4)
        self.assertEqual(s.mean, 2.5)
        self.assertEqual(s.median, 2.5)
        self.assertEqual(s.minimum, 1.0)
        self.assertEqual(s.maximum, 4.0)
        self.assertAlmostEqual(s.stdev, 1.2909944487358056, places=9)  # sample stdev (n - 1)

    def test_odd_count_median(self):
        self.assertEqual(summarize([3.0, 1.0, 2.0]).median, 2.0)

    def test_even_count_median(self):
        self.assertEqual(summarize([4.0, 1.0, 3.0, 2.0]).median, 2.5)

    def test_unsorted_input_is_handled(self):
        s = summarize([5.0, 1.0, 4.0, 2.0, 3.0])
        self.assertEqual((s.minimum, s.maximum, s.median, s.mean), (1.0, 5.0, 3.0, 3.0))

    def test_single_sample_has_no_stdev(self):
        s = summarize([2.0])
        self.assertEqual(s.n, 1)
        self.assertIsNone(s.stdev)
        self.assertEqual((s.mean, s.median, s.minimum, s.maximum), (2.0, 2.0, 2.0, 2.0))

    def test_identical_samples_have_zero_stdev(self):
        self.assertEqual(summarize([2.0, 2.0, 2.0]).stdev, 0.0)

    def test_zero_durations_are_accepted(self):
        s = summarize([0.0, 0.0])
        self.assertEqual((s.mean, s.stdev), (0.0, 0.0))

    def test_accepts_any_iterable(self):
        self.assertEqual(summarize(x for x in (1.0, 2.0, 3.0)).n, 3)
        self.assertEqual(summarize((1.0, 2.0)).n, 2)

    def test_input_is_not_modified(self):
        data = [3.0, 1.0, 2.0]
        summarize(data)
        self.assertEqual(data, [3.0, 1.0, 2.0])

    def test_empty_input_raises(self):
        with self.assertRaises(ValueError):
            summarize([])

    def test_non_finite_or_negative_values_raise(self):
        for bad in (float("nan"), float("inf"), float("-inf"), -0.001):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    summarize([1.0, bad])

    def test_non_numbers_raise(self):
        for bad in ("1.0", None, True, [1]):
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    summarize([bad])


class TestSummaryToDict(unittest.TestCase):
    def test_to_dict_has_expected_keys_and_values(self):
        d = summarize([1.0, 3.0]).to_dict()
        self.assertEqual(set(d), {"n", "mean", "median", "minimum", "maximum", "stdev"})
        self.assertEqual((d["n"], d["mean"], d["median"]), (2, 2.0, 2.0))

    def test_to_dict_is_json_serializable_including_missing_stdev(self):
        text = json.dumps(summarize([1.0]).to_dict())
        self.assertIn('"stdev": null', text)
        self.assertIsNone(json.loads(text)["stdev"])


class TestBuildStageReport(unittest.TestCase):
    def test_raw_samples_keep_original_order_beside_summary(self):
        report = build_stage_report({"forward": [3.0, 1.0, 2.0], "pre": [0.5]})
        self.assertEqual(list(report), ["forward", "pre"])
        self.assertEqual(report["forward"]["samples"], [3.0, 1.0, 2.0])
        self.assertEqual(report["forward"]["summary"]["median"], 2.0)
        self.assertEqual(report["pre"]["summary"]["n"], 1)

    def test_report_is_json_serializable_and_round_trips(self):
        report = build_stage_report({"forward": [0.3, 0.1, 0.2], "single": [0.5]})
        self.assertEqual(json.loads(json.dumps(report)), report)

    def test_report_does_not_alias_the_input_lists(self):
        data = [1.0, 2.0]
        report = build_stage_report({"x": data})
        data.append(3.0)
        self.assertEqual(report["x"]["samples"], [1.0, 2.0])

    def test_integer_samples_are_stored_as_floats(self):
        report = build_stage_report({"x": [1, 2]})
        self.assertTrue(all(isinstance(v, float) for v in report["x"]["samples"]))

    def test_stage_without_samples_raises_and_names_the_stage(self):
        with self.assertRaisesRegex(ValueError, "stage 'x'"):
            build_stage_report({"x": []})

    def test_no_stages_gives_empty_report(self):
        self.assertEqual(build_stage_report({}), {})


class TestFormatStatsTable(unittest.TestCase):
    def test_converts_seconds_to_milliseconds(self):
        table = format_stats_table({"forward": summarize([0.1, 0.2, 0.3])})
        self.assertIn("forward", table)
        self.assertIn("mean (ms)", table)
        for expected in ("100.0", "200.0", "300.0"):  # min/stdev, mean/median, max
            self.assertIn(expected, table)

    def test_seconds_unit_uses_four_decimals(self):
        table = format_stats_table({"x": summarize([1.5, 2.5])}, unit="s")
        self.assertIn("mean (s)", table)
        self.assertIn("2.0000", table)  # mean and median
        self.assertIn("0.7071", table)  # sample stdev

    def test_single_sample_shows_na_for_stdev(self):
        self.assertIn("n/a", format_stats_table({"x": summarize([0.05])}))

    def test_rows_follow_input_order(self):
        stats = {
            "preprocessing": summarize([0.1]),
            "forward": summarize([0.2]),
            "post-processing": summarize([0.3]),
        }
        lines = format_stats_table(stats).splitlines()
        self.assertTrue(lines[2].startswith("preprocessing"))
        self.assertTrue(lines[3].startswith("forward"))
        self.assertTrue(lines[4].startswith("post-processing"))

    def test_all_lines_have_equal_width(self):
        stats = {"a": summarize([0.1, 0.2]), "much longer name": summarize([12.345])}
        lines = format_stats_table(stats).splitlines()
        self.assertEqual(len({len(line) for line in lines}), 1)

    def test_invalid_unit_raises(self):
        with self.assertRaises(ValueError):
            format_stats_table({"x": summarize([1.0])}, unit="us")

    def test_empty_stats_raise(self):
        with self.assertRaises(ValueError):
            format_stats_table({})


if __name__ == "__main__":
    unittest.main()