"""Validated data structures for OCR results."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real


def _validate_confidence(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("confidence must be a real number")

    result = float(value)

    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError("confidence must be between 0 and 1")

    return result


@dataclass(frozen=True)
class OCRTextRegion:
    """One text region returned by an OCR engine."""

    text: str
    confidence: float
    box: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("text must be a non-empty string")

        object.__setattr__(self, "text", self.text.strip())
        object.__setattr__(
            self, "confidence", _validate_confidence(self.confidence)
        )

        if isinstance(self.box, (str, bytes)) or not isinstance(
            self.box, Sequence
        ):
            raise TypeError("box must contain four coordinate points")

        if len(self.box) != 4:
            raise ValueError("box must contain exactly four points")

        points = []

        for point in self.box:
            if isinstance(point, (str, bytes)) or not isinstance(
                point, Sequence
            ) or len(point) != 2:
                raise ValueError("each point must contain two coordinates")

            coordinates = []

            for coordinate in point:
                if isinstance(coordinate, bool) or not isinstance(
                    coordinate, Real
                ):
                    raise TypeError("coordinates must be real numbers")

                coordinate = float(coordinate)

                if not math.isfinite(coordinate):
                    raise ValueError("coordinates must be finite")

                coordinates.append(coordinate)

            points.append(tuple(coordinates))

        object.__setattr__(self, "box", tuple(points))


@dataclass(frozen=True)
class RaceNumberCandidate:
    """A possible race number extracted from an OCR text region."""

    number: str
    confidence: float
    region_index: int
    raw_text: str

    def __post_init__(self) -> None:
        if not isinstance(self.number, str) or not re.fullmatch(
            r"\d{1,4}", self.number
        ):
            raise ValueError("number must contain between 1 and 4 digits")

        object.__setattr__(
            self, "confidence", _validate_confidence(self.confidence)
        )

        if (
            isinstance(self.region_index, bool)
            or not isinstance(self.region_index, int)
            or self.region_index < 0
        ):
            raise ValueError("region_index must be a non-negative integer")

        if not isinstance(self.raw_text, str) or not self.raw_text.strip():
            raise ValueError("raw_text must be a non-empty string")

        object.__setattr__(self, "raw_text", self.raw_text.strip())