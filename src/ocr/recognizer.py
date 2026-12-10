
"""High-level race-number recognition workflow."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Any

from PIL import Image

from .number_parser import parse_race_numbers
from .schemas import OCRTextRegion, RaceNumberCandidate


@dataclass(frozen=True)
class RaceNumberRecognition:
    """Complete OCR output for one input crop."""

    regions: tuple[OCRTextRegion, ...]
    candidates: tuple[RaceNumberCandidate, ...]


class RaceNumberRecognizer:
    """Combine OCR text detection and race-number parsing."""

    def __init__(
        self,
        adapter: Any,
        *,
        min_confidence: float = 0.0,
    ) -> None:
        if adapter is None or not callable(
            getattr(adapter, "read_text", None)
        ):
            raise TypeError("adapter must provide a callable read_text method")

        if isinstance(min_confidence, bool) or not isinstance(
            min_confidence, Real
        ):
            raise TypeError("min_confidence must be numeric")

        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be between 0 and 1")

        self.adapter = adapter
        self.min_confidence = float(min_confidence)

    def recognize(self, image: Image.Image) -> RaceNumberRecognition:
        """Recognize text and extract possible race numbers."""
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL.Image.Image")

        regions = self.adapter.read_text(image)

        candidates = parse_race_numbers(
            regions,
            min_confidence=self.min_confidence,
        )

        return RaceNumberRecognition(
            regions=regions,
            candidates=candidates,
        )
