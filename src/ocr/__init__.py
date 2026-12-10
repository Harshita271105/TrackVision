"""OCR functionality for TrackVision."""

from .adapter import EasyOCRAdapter
from .number_parser import parse_race_numbers
from .recognizer import RaceNumberRecognition, RaceNumberRecognizer
from .schemas import OCRTextRegion, RaceNumberCandidate

__all__ = [
    "EasyOCRAdapter",
    "OCRTextRegion",
    "RaceNumberCandidate",
    "RaceNumberRecognition",
    "RaceNumberRecognizer",
    "parse_race_numbers",
]