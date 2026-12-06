"""
probe_timing.py - benchmark loop and detection fingerprint (Stage 3B-2, step 2).

Standard library only: no torch, no Transformers, no Pillow. The stages are passed in
as plain functions and the clock is injectable, so the loop can be unit-tested with a
fake clock. All durations are in SECONDS.

Clock reads per run (this matches the timed section of run_probe.py):
    without load:  t0 (before preprocess), t1, t2, t3 (after postprocess)   -> 4 reads
    with load:     t_load (before load) then the 4 reads above               -> 5 reads
    preprocessing = t1 - t0, forward = t2 - t1, postprocessing = t3 - t2,
    total = t3 - t0 (excludes image loading),
    image_load = t0 - t_load, end_to_end = t3 - t_load (only when load is given).
The fingerprint function (if any) runs AFTER the last clock read, so it is not timed.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

# Rounding applied before fingerprinting (see detection_fingerprint).
SCORE_DECIMALS = 4
BOX_DECIMALS = 1

_NO_SOURCE = object()  # distinguishes "no source given" from source=None


@dataclass(frozen=True)
class Run:
    """Timings (seconds) of one run. image_load and end_to_end are None without load."""

    preprocessing: float
    forward: float
    postprocessing: float
    total: float
    image_load: Optional[float] = None
    end_to_end: Optional[float] = None
    fingerprint: Optional[str] = None


@dataclass(frozen=True)
class BenchmarkResult:
    """All warm-up runs and all measured runs, each in execution order."""

    warmup: Tuple[Run, ...]
    measured: Tuple[Run, ...]

    def stage_samples(self) -> Dict[str, List[float]]:
        """Seconds per stage for the MEASURED runs only (warm-up excluded), in run order.

        image_load and end_to_end appear only when the load stage was timed.
        """
        stages = ["preprocessing", "forward", "postprocessing", "total"]
        if self.measured and self.measured[0].image_load is not None:
            stages = ["image_load"] + stages + ["end_to_end"]
        return {stage: [getattr(run, stage) for run in self.measured] for stage in stages}

    def fingerprints_identical(self) -> Optional[bool]:
        """True if every run (warm-up included) produced the same fingerprint.

        None when no fingerprint function was supplied. This shows repeatability of
        this benchmark's own computation only; it does not show that the benchmark
        matches run_probe.py.
        """
        prints = [run.fingerprint for run in self.warmup + self.measured]
        if all(p is None for p in prints):
            return None
        return len(set(prints)) == 1


def _check_count(name: str, value: Any, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")


def run_benchmark(
    *,
    preprocess: Callable[[Any], Any],
    forward: Callable[[Any], Any],
    postprocess: Callable[[Any], Any],
    source: Any = _NO_SOURCE,
    load: Optional[Callable[[], Any]] = None,
    warmup: int = 2,
    iterations: int = 10,
    clock: Callable[[], float] = time.perf_counter,
    fingerprint: Optional[Callable[[Any], str]] = None,
) -> BenchmarkResult:
    """Run `warmup` untracked-in-statistics runs, then `iterations` measured runs.

    Each run does: data = load() or source; inputs = preprocess(data);
    outputs = forward(inputs); result = postprocess(outputs). Exactly one of
    `source` (a fixed object, may be None) and `load` (called every run, timed
    separately) must be given. Exceptions from any stage propagate immediately.
    `fingerprint`, if given, is applied to postprocess's result after timing ends.
    """
    _check_count("warmup", warmup, 0)
    _check_count("iterations", iterations, 1)
    if load is None and source is _NO_SOURCE:
        raise ValueError("provide either source or load")
    if load is not None and source is not _NO_SOURCE:
        raise ValueError("provide only one of source and load")

    def one_run() -> Run:
        t_load: Optional[float] = None
        if load is not None:
            t_load = clock()
            data = load()
        else:
            data = source
        t0 = clock()
        inputs = preprocess(data)
        t1 = clock()
        outputs = forward(inputs)
        t2 = clock()
        result = postprocess(outputs)
        t3 = clock()

        reads = ([t_load] if t_load is not None else []) + [t0, t1, t2, t3]
        if any(later < earlier for earlier, later in zip(reads, reads[1:])):
            raise ValueError("clock went backwards; durations would be negative")

        return Run(
            preprocessing=t1 - t0,
            forward=t2 - t1,
            postprocessing=t3 - t2,
            total=t3 - t0,
            image_load=None if t_load is None else t0 - t_load,
            end_to_end=None if t_load is None else t3 - t_load,
            fingerprint=fingerprint(result) if fingerprint is not None else None,
        )

    warmup_runs = tuple(one_run() for _ in range(warmup))
    measured_runs = tuple(one_run() for _ in range(iterations))
    return BenchmarkResult(warmup=warmup_runs, measured=measured_runs)


def _rounded(value: Any, decimals: int) -> float:
    # "+ 0.0" turns a rounded -0.0 into 0.0 so that -0.04 and 0.0 fingerprint alike.
    return round(float(value), decimals) + 0.0


def detection_fingerprint(detections: Iterable[Any]) -> str:
    """Short hash of a list of detections, for comparing runs of the same computation.

    Each detection (needs .label_id, .label, .score, .box) becomes one line:
      label_id (exact) | label (exact) | score rounded to SCORE_DECIMALS (4) |
      box coordinates rounded to BOX_DECIMALS (1).
    The lines are sorted, so the order of the detections does not matter. The result
    is the first 16 hex characters of the SHA-256 of the joined lines.

    Equal fingerprints across runs show this benchmark produced the same detections
    each time (to the rounding above); they do NOT show that it matches run_probe.py.
    A value lying exactly on a rounding boundary could flip between runs and would
    then show up as a clear mismatch. Labels are assumed not to contain "|" or newlines.
    """
    lines: List[str] = []
    for det in detections:
        box = tuple(det.box)
        if len(box) != 4:
            raise ValueError(f"expected 4 box values, got {len(box)}")
        coords = ",".join(f"{_rounded(v, BOX_DECIMALS):.{BOX_DECIMALS}f}" for v in box)
        score = f"{_rounded(det.score, SCORE_DECIMALS):.{SCORE_DECIMALS}f}"
        lines.append(f"{int(det.label_id)}|{det.label}|{score}|{coords}")
    lines.sort()
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16]