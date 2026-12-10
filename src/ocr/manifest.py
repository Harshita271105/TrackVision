
"""Independent, resumable JSONL manifest for OCR crop results."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .schemas import OCRTextRegion, RaceNumberCandidate

SCHEMA_VERSION = 1
HEADER_TYPE = "trackvision_ocr_manifest"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _relative_path(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty relative path")

    path = PurePosixPath(value.replace("\\", "/"))

    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{field} must remain within its root directory")

    return path.as_posix()


@dataclass(frozen=True)
class OCRManifestConfig:
    """Settings that identify one OCR processing configuration."""

    engine_id: str = "easyocr-1.7.2"
    languages: tuple[str, ...] = ("en",)
    min_confidence: float = 0.20

    def __post_init__(self) -> None:
        if not isinstance(self.engine_id, str) or not self.engine_id.strip():
            raise ValueError("engine_id must be a non-empty string")

        if (
            not isinstance(self.languages, (list, tuple))
            or not self.languages
            or any(not isinstance(item, str) or not item.strip()
                   for item in self.languages)
        ):
            raise ValueError("languages must contain non-empty strings")

        if isinstance(self.min_confidence, bool) or not isinstance(
            self.min_confidence, (int, float)
        ):
            raise TypeError("min_confidence must be numeric")

        confidence = float(self.min_confidence)
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("min_confidence must be between 0 and 1")

        object.__setattr__(self, "engine_id", self.engine_id.strip())
        object.__setattr__(self, "languages", tuple(self.languages))
        object.__setattr__(self, "min_confidence", confidence)

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine_id": self.engine_id,
            "languages": list(self.languages),
            "min_confidence": self.min_confidence,
        }

    @property
    def fingerprint(self) -> str:
        encoded = _canonical_json(self.to_dict()).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class OCRCropRecord:
    """OCR results or an error for one detected-object crop."""

    crop_id: str
    image_id: str
    source_path: str
    crop_path: str
    detection_index: int
    regions: tuple[OCRTextRegion, ...] = ()
    candidates: tuple[RaceNumberCandidate, ...] = ()
    status: str = "ok"
    error: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.crop_id, str) or not _SHA256_RE.fullmatch(self.crop_id):
            raise ValueError("crop_id must be a lowercase SHA-256 digest")

        if not isinstance(self.image_id, str) or not _SHA256_RE.fullmatch(self.image_id):
            raise ValueError("image_id must be a lowercase SHA-256 digest")

        if not isinstance(self.source_path, str) or not self.source_path.strip():
            raise ValueError("source_path must be non-empty")

        object.__setattr__(
            self, "crop_path", _relative_path(self.crop_path, "crop_path")
        )

        if (
            isinstance(self.detection_index, bool)
            or not isinstance(self.detection_index, int)
            or self.detection_index < 0
        ):
            raise ValueError("detection_index must be a non-negative integer")

        if self.status not in {"ok", "error"}:
            raise ValueError("status must be 'ok' or 'error'")

        if self.status == "ok" and self.error is not None:
            raise ValueError("successful OCR records cannot contain an error")

        if self.status == "error":
            if not isinstance(self.error, str) or not self.error.strip():
                raise ValueError("error records require an error message")
            if self.regions or self.candidates:
                raise ValueError("error records cannot contain OCR results")

        if any(not isinstance(x, OCRTextRegion) for x in self.regions):
            raise TypeError("regions must contain OCRTextRegion objects")

        if any(not isinstance(x, RaceNumberCandidate) for x in self.candidates):
            raise TypeError("candidates must contain RaceNumberCandidate objects")

        object.__setattr__(self, "regions", tuple(self.regions))
        object.__setattr__(self, "candidates", tuple(self.candidates))

    def to_dict(self) -> dict[str, Any]:
        return {
            "crop_id": self.crop_id,
            "image_id": self.image_id,
            "source_path": self.source_path,
            "crop_path": self.crop_path,
            "detection_index": self.detection_index,
            "regions": [
                {
                    "text": region.text,
                    "confidence": region.confidence,
                    "box": [list(point) for point in region.box],
                }
                for region in self.regions
            ],
            "candidates": [
                {
                    "number": item.number,
                    "confidence": item.confidence,
                    "region_index": item.region_index,
                    "raw_text": item.raw_text,
                }
                for item in self.candidates
            ],
            "status": self.status,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "OCRCropRecord":
        expected = {
            "crop_id", "image_id", "source_path", "crop_path",
            "detection_index", "regions", "candidates", "status", "error",
        }
        if not isinstance(value, dict) or set(value) != expected:
            raise ValueError("invalid OCR crop record fields")

        regions = tuple(
            OCRTextRegion(
                text=item["text"],
                confidence=item["confidence"],
                box=tuple(tuple(point) for point in item["box"]),
            )
            for item in value["regions"]
        )

        candidates = tuple(
            RaceNumberCandidate(**item) for item in value["candidates"]
        )

        return cls(
            crop_id=value["crop_id"],
            image_id=value["image_id"],
            source_path=value["source_path"],
            crop_path=value["crop_path"],
            detection_index=value["detection_index"],
            regions=regions,
            candidates=candidates,
            status=value["status"],
            error=value["error"],
        )


class OCRManifest:
    """Append-only OCR manifest with resume and retry support."""

    def __init__(
        self,
        path: str | Path,
        config: OCRManifestConfig,
    ) -> None:
        if not isinstance(config, OCRManifestConfig):
            raise TypeError("config must be an OCRManifestConfig")

        self.path = Path(path)
        self.config = config
        self.path.parent.mkdir(parents=True, exist_ok=True)

        if not self.path.exists():
            header = {
                "record_type": HEADER_TYPE,
                "schema_version": SCHEMA_VERSION,
                "config": config.to_dict(),
                "config_sha256": config.fingerprint,
            }
            with self.path.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(_canonical_json(header) + "\n")
                handle.flush()

        self._records: list[OCRCropRecord] = []
        self._latest: dict[str, OCRCropRecord] = {}
        self._load()

    def _load(self) -> None:
        data = self.path.read_bytes()
        if not data:
            raise ValueError("OCR manifest is empty")

        lines = data.splitlines(keepends=True)
        truncated = bool(lines and not lines[-1].endswith((b"\n", b"\r")))

        if truncated:
            lines = lines[:-1]

        if not lines:
            raise ValueError("OCR manifest has no complete header")

        parsed = [
            json.loads(line.decode("utf-8"))
            for line in lines
            if line.strip()
        ]

        header = parsed[0]
        expected_header_fields = {
            "record_type", "schema_version", "config", "config_sha256"
        }

        if not isinstance(header, dict) or set(header) != expected_header_fields:
            raise ValueError("invalid OCR manifest header")

        if header["record_type"] != HEADER_TYPE:
            raise ValueError("not a TrackVision OCR manifest")

        if header["schema_version"] != SCHEMA_VERSION:
            raise ValueError("unsupported OCR manifest schema version")

        stored_config = OCRManifestConfig(
            engine_id=header["config"]["engine_id"],
            languages=tuple(header["config"]["languages"]),
            min_confidence=header["config"]["min_confidence"],
        )

        if header["config_sha256"] != stored_config.fingerprint:
            raise ValueError("OCR manifest configuration fingerprint is invalid")

        if stored_config != self.config:
            raise ValueError("OCR manifest configuration does not match")

        for item in parsed[1:]:
            record = OCRCropRecord.from_dict(item)
            self._records.append(record)
            self._latest[record.crop_id] = record

        if truncated:
            last_newline = max(data.rfind(b"\n"), data.rfind(b"\r"))
            with self.path.open("r+b") as handle:
                handle.truncate(last_newline + 1)
                handle.flush()

    @property
    def records(self) -> tuple[OCRCropRecord, ...]:
        return tuple(self._records)

    @property
    def latest_records(self) -> dict[str, OCRCropRecord]:
        return dict(self._latest)

    def should_process(self, crop_id: str) -> bool:
        previous = self._latest.get(crop_id)
        return previous is None or previous.status == "error"

    def append(self, record: OCRCropRecord) -> None:
        if not isinstance(record, OCRCropRecord):
            raise TypeError("record must be an OCRCropRecord")

        if not self.should_process(record.crop_id):
            raise ValueError(f"crop {record.crop_id} already succeeded")

        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(_canonical_json(record.to_dict()) + "\n")
            handle.flush()

        self._records.append(record)
        self._latest[record.crop_id] = record
