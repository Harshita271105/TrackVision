"""
probe_stats.py - timing statistics for the RT-DETR benchmark (Stage 3B-2, step 1).

Standard library only: no torch, no Transformers, no Pillow. All durations are in
SECONDS (as returned by time.perf_counter differences); only the text table converts
them for display.
"""

from __future__ import annotations

import math
import numbers
import statistics
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


@dataclass(frozen=True)
class Summary:
    """Descriptive statistics for one list of durations (seconds).

    stdev is the SAMPLE standard deviation (n - 1) and is None when n < 2.
    """

    n: int
    mean: float
    median: float
    minimum: float
    maximum: float
    stdev: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def summarize(samples: Iterable[float]) -> Summary:
    """Summarize durations in seconds.

    Every value must be a real number (not a bool, string or None), finite and
    non-negative; the input must not be empty. The input is not modified.
    """
    values: List[float] = []
    for value in samples:
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise TypeError(f"samples must be real numbers, got {value!r}")
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"samples must be finite and non-negative, got {value}")
        values.append(value)
    if not values:
        raise ValueError("cannot summarize an empty list of samples")

    return Summary(
        n=len(values),
        mean=statistics.fmean(values),
        median=statistics.median(values),
        minimum=min(values),
        maximum=max(values),
        stdev=statistics.stdev(values) if len(values) >= 2 else None,
    )


def build_stage_report(
    samples_by_stage: Mapping[str, Sequence[float]],
) -> Dict[str, Dict[str, Any]]:
    """Raw samples plus summary per stage, ready for json.dump.

    Returns {stage: {"samples": [...], "summary": {...}}}. The raw samples keep
    their original order and are copied, so later changes to the input lists do
    not affect the report. Stage order follows the input mapping.
    """
    report: Dict[str, Dict[str, Any]] = {}
    for stage, samples in samples_by_stage.items():
        raw = list(samples)
        try:
            summary = summarize(raw)
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"stage {stage!r}: {exc}") from exc
        report[stage] = {
            "samples": [float(v) for v in raw],
            "summary": summary.to_dict(),
        }
    return report


# unit -> (multiplier applied to seconds, decimals shown)
_UNITS = {"s": (1.0, 4), "ms": (1000.0, 1)}


def format_stats_table(stats: Mapping[str, Summary], unit: str = "ms") -> str:
    """Aligned text table, one row per stage, values converted from seconds."""
    if unit not in _UNITS:
        raise ValueError(f"unit must be one of {sorted(_UNITS)}, got {unit!r}")
    if not stats:
        raise ValueError("no stages to format")
    factor, decimals = _UNITS[unit]

    def number(value: Optional[float]) -> str:
        return "n/a" if value is None else f"{value * factor:.{decimals}f}"

    header = [
        "stage",
        "n",
        f"mean ({unit})",
        f"median ({unit})",
        f"min ({unit})",
        f"max ({unit})",
        f"stdev ({unit})",
    ]
    rows = [
        [
            name,
            str(s.n),
            number(s.mean),
            number(s.median),
            number(s.minimum),
            number(s.maximum),
            number(s.stdev),
        ]
        for name, s in stats.items()
    ]
    widths = [max(len(row[i]) for row in [header] + rows) for i in range(len(header))]

    def line(cells: List[str]) -> str:
        return "  ".join(
            cell.ljust(width) if i == 0 else cell.rjust(width)
            for i, (cell, width) in enumerate(zip(cells, widths))
        )

    separator = "  ".join("-" * width for width in widths)
    return "\n".join([line(header), separator] + [line(row) for row in rows])