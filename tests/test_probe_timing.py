"""Unit tests for experiments/rtdetr_probe/probe_timing.py (fake clock; standard library only)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "rtdetr_probe"))

from probe_timing import (  # noqa: E402
    BOX_DECIMALS,
    SCORE_DECIMALS,
    detection_fingerprint,
    run_benchmark,
)
from probe_utils import Detection  # noqa: E402


class FakeClock:
    """Returns pre-set readings in order; fails loudly if read too often."""

    def __init__(self, readings):
        self._readings = list(readings)
        self.calls = 0

    def __call__(self):
        if self.calls >= len(self._readings):
            raise AssertionError("clock was read more often than expected")
        value = self._readings[self.calls]
        self.calls += 1
        return value


def make_readings(runs, with_load=False):
    """Clock readings for runs given as (pre, fwd, post) or (pre, fwd, post, load).

    Durations are multiples of 0.5 so every sum is exact in floating point. A 100 s
    idle gap follows each run and must never show up in any duration.
    """
    readings, t = [], 0.0
    for run in runs:
        if with_load:
            pre, fwd, post, load = run
            readings.append(t)       # before load
            t += load
        else:
            pre, fwd, post = run
        readings.append(t)           # t0: before preprocess
        t += pre
        readings.append(t)           # t1
        t += fwd
        readings.append(t)           # t2
        t += post
        readings.append(t)           # t3
        t += 100.0
    return readings


def make_stages(events=None):
    """Stage functions that record their calls and tag their outputs."""
    events = [] if events is None else events

    def preprocess(x):
        events.append(("preprocess", x))
        return ("pre", x)

    def forward(x):
        events.append(("forward", x))
        return ("fwd", x)

    def postprocess(x):
        events.append(("postprocess", x))
        return ("post", x)

    return events, {"preprocess": preprocess, "forward": forward, "postprocess": postprocess}


class TestRunBenchmark(unittest.TestCase):
    def test_runs_warmup_plus_measured_iterations(self):
        events, fns = make_stages()
        clock = FakeClock(make_readings([(1.0, 2.0, 3.0)] * 3))
        result = run_benchmark(**fns, source="img", warmup=1, iterations=2, clock=clock)
        self.assertEqual((len(result.warmup), len(result.measured)), (1, 2))
        self.assertEqual(len(events), 9)  # 3 runs x 3 stages

    def test_stage_durations_come_from_the_clock(self):
        _, fns = make_stages()
        clock = FakeClock(make_readings([(1.0, 2.0, 3.0), (0.5, 1.5, 2.5)]))
        result = run_benchmark(**fns, source="img", warmup=0, iterations=2, clock=clock)
        first, second = result.measured
        self.assertEqual(
            (first.preprocessing, first.forward, first.postprocessing, first.total),
            (1.0, 2.0, 3.0, 6.0),
        )
        self.assertEqual(
            (second.preprocessing, second.forward, second.postprocessing, second.total),
            (0.5, 1.5, 2.5, 4.5),
        )

    def test_warmup_runs_are_excluded_from_measured_samples(self):
        _, fns = make_stages()
        runs = [(10.0, 20.0, 30.0), (1.0, 2.0, 3.0), (1.0, 2.0, 3.0)]
        clock = FakeClock(make_readings(runs))
        result = run_benchmark(**fns, source="img", warmup=1, iterations=2, clock=clock)
        self.assertEqual(result.warmup[0].forward, 20.0)
        samples = result.stage_samples()
        self.assertEqual(samples["forward"], [2.0, 2.0])
        self.assertEqual(samples["total"], [6.0, 6.0])

    def test_stages_run_in_order_and_each_output_feeds_the_next(self):
        events, fns = make_stages()
        clock = FakeClock(make_readings([(1.0, 2.0, 3.0)] * 2))
        run_benchmark(**fns, source="img", warmup=0, iterations=2, clock=clock)
        self.assertEqual(
            events[:3],
            [
                ("preprocess", "img"),
                ("forward", ("pre", "img")),
                ("postprocess", ("fwd", ("pre", "img"))),
            ],
        )
        self.assertEqual([name for name, _ in events], ["preprocess", "forward", "postprocess"] * 2)

    def test_each_run_reads_the_clock_four_times_without_image_load(self):
        _, fns = make_stages()
        clock = FakeClock(make_readings([(1.0, 2.0, 3.0)] * 3))
        run_benchmark(**fns, source="img", warmup=1, iterations=2, clock=clock)
        self.assertEqual(clock.calls, 4 * 3)

    def test_invalid_counts_raise_before_any_stage_runs(self):
        cases = [
            (ValueError, {"warmup": -1, "iterations": 1}),
            (ValueError, {"warmup": 0, "iterations": 0}),
            (ValueError, {"warmup": 0, "iterations": -3}),
            (TypeError, {"warmup": 2.0, "iterations": 1}),
            (TypeError, {"warmup": 0, "iterations": "3"}),
            (TypeError, {"warmup": 0, "iterations": True}),
            (TypeError, {"warmup": True, "iterations": 1}),
            (TypeError, {"warmup": None, "iterations": 1}),
        ]
        for error, counts in cases:
            with self.subTest(**{k: repr(v) for k, v in counts.items()}):
                events, fns = make_stages()
                with self.assertRaises(error):
                    run_benchmark(**fns, source="img", clock=FakeClock([]), **counts)
                self.assertEqual(events, [])

    def test_exception_in_each_stage_propagates_and_stops_the_run(self):
        order = ["preprocess", "forward", "postprocess"]
        for index, failing in enumerate(order):
            with self.subTest(stage=failing):
                called = []
                _, fns = make_stages()

                def boom(x, name=failing):
                    called.append(name)
                    raise RuntimeError("boom")

                def recorder(name, fn):
                    def wrapper(x):
                        called.append(name)
                        return fn(x)
                    return wrapper

                wrapped = {n: recorder(n, fns[n]) for n in order}
                wrapped[failing] = boom
                clock = FakeClock(make_readings([(1.0, 2.0, 3.0)] * 2))
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    run_benchmark(**wrapped, source="img", warmup=1, iterations=1, clock=clock)
                self.assertEqual(called, order[: index + 1])  # later stages never ran

    def test_exception_in_a_measured_run_propagates(self):
        _, fns = make_stages()
        counter = {"forward": 0}
        original = fns["forward"]

        def flaky(x):
            counter["forward"] += 1
            if counter["forward"] == 3:  # 1 warm-up + 2 measured: fails in the last run
                raise RuntimeError("boom in measured run")
            return original(x)

        fns["forward"] = flaky
        clock = FakeClock(make_readings([(1.0, 2.0, 3.0)] * 3))
        with self.assertRaisesRegex(RuntimeError, "boom in measured run"):
            run_benchmark(**fns, source="img", warmup=1, iterations=2, clock=clock)

    def test_clock_going_backwards_raises(self):
        _, fns = make_stages()
        clock = FakeClock([5.0, 4.0, 6.0, 7.0])
        with self.assertRaisesRegex(ValueError, "backwards"):
            run_benchmark(**fns, source="img", warmup=0, iterations=1, clock=clock)

    def test_exactly_one_of_source_or_load_is_required(self):
        _, fns = make_stages()
        with self.assertRaises(ValueError):
            run_benchmark(**fns, warmup=0, iterations=1, clock=FakeClock([]))
        with self.assertRaises(ValueError):
            run_benchmark(
                **fns, source="x", load=lambda: "y", warmup=0, iterations=1, clock=FakeClock([])
            )
        # None is a perfectly valid source.
        events, fns = make_stages()
        run_benchmark(**fns, source=None, warmup=0, iterations=1, clock=FakeClock([0.0, 1.0, 2.0, 3.0]))
        self.assertEqual(events[0], ("preprocess", None))

    def test_image_load_is_timed_separately(self):
        events, fns = make_stages()
        loads = []

        def load():
            loads.append(1)
            return "loaded"

        clock = FakeClock(make_readings([(1.0, 2.0, 3.0, 4.0)] * 2, with_load=True))
        result = run_benchmark(**fns, load=load, warmup=0, iterations=2, clock=clock)
        run = result.measured[0]
        self.assertEqual(run.image_load, 4.0)
        self.assertEqual(run.total, 6.0)        # excludes the load
        self.assertEqual(run.end_to_end, 10.0)  # includes the load
        self.assertEqual(events[0], ("preprocess", "loaded"))
        self.assertEqual(len(loads), 2)         # loaded once per run
        self.assertEqual(clock.calls, 5 * 2)

    def test_image_load_fields_are_none_without_load(self):
        _, fns = make_stages()
        clock = FakeClock(make_readings([(1.0, 2.0, 3.0)]))
        run = run_benchmark(**fns, source="img", warmup=0, iterations=1, clock=clock).measured[0]
        self.assertIsNone(run.image_load)
        self.assertIsNone(run.end_to_end)

    def test_stage_samples_keys_and_order(self):
        _, fns = make_stages()
        plain = run_benchmark(
            **fns, source="img", warmup=0, iterations=1,
            clock=FakeClock(make_readings([(1.0, 2.0, 3.0)])),
        )
        self.assertEqual(
            list(plain.stage_samples()), ["preprocessing", "forward", "postprocessing", "total"]
        )
        with_load = run_benchmark(
            **fns, load=lambda: "img", warmup=0, iterations=1,
            clock=FakeClock(make_readings([(1.0, 2.0, 3.0, 4.0)], with_load=True)),
        )
        self.assertEqual(
            list(with_load.stage_samples()),
            ["image_load", "preprocessing", "forward", "postprocessing", "total", "end_to_end"],
        )

    def test_stage_samples_are_in_run_order(self):
        _, fns = make_stages()
        clock = FakeClock(make_readings([(1.0, 2.0, 3.0), (1.0, 4.0, 3.0), (1.0, 6.0, 3.0)]))
        result = run_benchmark(**fns, source="img", warmup=0, iterations=3, clock=clock)
        self.assertEqual(result.stage_samples()["forward"], [2.0, 4.0, 6.0])

    def test_fingerprint_is_computed_after_postprocessing_from_its_output(self):
        events, fns = make_stages()

        def fingerprint(x):
            events.append(("fingerprint", x))
            return "fp"

        clock = FakeClock(make_readings([(1.0, 2.0, 3.0)]))
        result = run_benchmark(
            **fns, source="img", fingerprint=fingerprint, warmup=0, iterations=1, clock=clock
        )
        self.assertEqual(
            [name for name, _ in events], ["preprocess", "forward", "postprocess", "fingerprint"]
        )
        self.assertEqual(events[-1][1], ("post", ("fwd", ("pre", "img"))))
        self.assertEqual(result.measured[0].fingerprint, "fp")
        self.assertEqual(clock.calls, 4)  # computing the fingerprint added no clock reads

    def test_fingerprints_identical_reports_agreement_difference_and_absence(self):
        def run_with(fingerprint):
            _, fns = make_stages()
            clock = FakeClock(make_readings([(1.0, 2.0, 3.0)] * 3))
            return run_benchmark(
                **fns, source="img", fingerprint=fingerprint, warmup=1, iterations=2, clock=clock
            )

        self.assertIs(run_with(lambda x: "same").fingerprints_identical(), True)
        counter = iter(range(100))
        self.assertIs(run_with(lambda x: str(next(counter))).fingerprints_identical(), False)
        self.assertIsNone(run_with(None).fingerprints_identical())

    def test_fingerprint_consistency_includes_warmup_runs(self):
        _, fns = make_stages()
        calls = []

        def fingerprint(x):
            calls.append(1)
            return "x" if len(calls) == 1 else "y"  # only the warm-up run differs

        clock = FakeClock(make_readings([(1.0, 2.0, 3.0)] * 3))
        result = run_benchmark(
            **fns, source="img", fingerprint=fingerprint, warmup=1, iterations=2, clock=clock
        )
        self.assertEqual({run.fingerprint for run in result.measured}, {"y"})
        self.assertIs(result.fingerprints_identical(), False)


def det(label_id=0, label="person", score=0.9, box=(10.0, 20.0, 110.0, 70.0)):
    return Detection(label_id=label_id, label=label, score=score, box=box)


class TestDetectionFingerprint(unittest.TestCase):
    def test_same_detections_give_same_fingerprint(self):
        self.assertEqual(detection_fingerprint([det()]), detection_fingerprint([det()]))

    def test_order_does_not_matter(self):
        a = det(label_id=0, label="person")
        b = det(label_id=3, label="motorbike", box=(1.0, 2.0, 3.0, 4.0))
        self.assertEqual(detection_fingerprint([a, b]), detection_fingerprint([b, a]))

    def test_float_noise_below_the_rounding_is_ignored(self):
        base = det(score=0.91234, box=(10.04, 20.0, 110.0, 70.0))
        noisy = det(score=0.91234 + 1e-9, box=(10.04 + 1e-9, 20.0, 110.0, 70.0))
        self.assertEqual(detection_fingerprint([base]), detection_fingerprint([noisy]))

    def test_changes_beyond_the_rounding_are_detected(self):
        base = [det(score=0.9123)]
        variants = {
            "score": [det(score=0.9124)],
            "box": [det(score=0.9123, box=(10.1, 20.0, 110.0, 70.0))],
            "label_id": [det(score=0.9123, label_id=3)],
            "label": [det(score=0.9123, label="motorbike")],
            "extra detection": [det(score=0.9123), det(score=0.5)],
            "missing detection": [],
        }
        for name, other in variants.items():
            with self.subTest(change=name):
                self.assertNotEqual(detection_fingerprint(base), detection_fingerprint(other))

    def test_negative_zero_is_normalized(self):
        a = det(box=(-0.04, 0.0, 10.0, 20.0))
        b = det(box=(0.0, 0.0, 10.0, 20.0))
        self.assertEqual(detection_fingerprint([a]), detection_fingerprint([b]))

    def test_empty_detections_have_a_stable_fingerprint(self):
        self.assertEqual(detection_fingerprint([]), detection_fingerprint([]))
        self.assertNotEqual(detection_fingerprint([]), detection_fingerprint([det()]))

    def test_fingerprint_is_16_lowercase_hex_characters(self):
        value = detection_fingerprint([det()])
        self.assertEqual(len(value), 16)
        self.assertTrue(set(value) <= set("0123456789abcdef"))

    def test_box_must_have_four_values(self):
        for box in ((1.0, 2.0, 3.0), (1.0, 2.0, 3.0, 4.0, 5.0)):
            with self.subTest(box=box):
                with self.assertRaises(ValueError):
                    detection_fingerprint([det(box=box)])

    def test_accepts_any_iterable(self):
        items = [det(), det(label_id=3, label="motorbike")]
        self.assertEqual(
            detection_fingerprint(d for d in items), detection_fingerprint(items)
        )

    def test_rounding_constants_are_the_documented_ones(self):
        self.assertEqual((SCORE_DECIMALS, BOX_DECIMALS), (4, 1))


if __name__ == "__main__":
    unittest.main()