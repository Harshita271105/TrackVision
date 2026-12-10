
"""Extract possible race numbers from OCR text regions."""

from __future__ import annotations

import re
from collections.abc import Sequence

from .schemas import OCRTextRegion, RaceNumberCandidate

_NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])#?\s*(\d{1,4})(?![A-Za-z0-9])"
)


def parse_race_numbers(
    regions: Sequence[OCRTextRegion],
    *,
    min_confidence: float = 0.0,
) -> tuple[RaceNumberCandidate, ...]:
    """Extract numeric candidates while preserving their OCR confidence."""

    if isinstance(regions, (str, bytes)) or not isinstance(regions, Sequence):
        raise TypeError("regions must be a sequence of OCRTextRegion objects")

    if isinstance(min_confidence, bool) or not isinstance(
        min_confidence, (int, float)
    ):
        raise TypeError("min_confidence must be numeric")

    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence must be between 0 and 1")

    candidates = []

    for region_index, region in enumerate(regions):
        if not isinstance(region, OCRTextRegion):
            raise TypeError("every item must be an OCRTextRegion")

        if region.confidence < min_confidence:
            continue

        for match in _NUMBER_PATTERN.finditer(region.text):
            candidates.append(
                RaceNumberCandidate(
                    number=match.group(1),
                    confidence=region.confidence,
                    region_index=region_index,
                    raw_text=region.text,
                )
            )

    return tuple(candidates)
