"""OCR functionality for TrackVision."""

from .adapter import EasyOCRAdapter
from .enhanced import (
    EnhancedRaceNumberRecognizer,
    EntityOCRResult,
    preprocess_for_race_ocr,
    select_best_race_number,
)
from .number_parser import parse_race_numbers
from .recognizer import RaceNumberRecognition, RaceNumberRecognizer
from .schemas import OCRTextRegion, RaceNumberCandidate

__all__ = [
    "EasyOCRAdapter",
    "EnhancedRaceNumberRecognizer",
    "EntityOCRResult",
    "OCRTextRegion",
    "RaceNumberCandidate",
    "RaceNumberRecognition",
    "RaceNumberRecognizer",
    "parse_race_numbers",
    "preprocess_for_race_ocr",
    "select_best_race_number",
]