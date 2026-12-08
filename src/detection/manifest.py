"""Resumable JSONL persistence for per-image detection results.

A manifest starts with one versioned header containing the detector
configuration. Each subsequent line is an :class:`ImageDetectionRecord`.
Records are append-only: a failed image may later receive a successful retry
record, and the latest record determines whether the image is complete.

This module is model-independent and uses only the Python standard library
plus TrackVision's lightweight detection schemas.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, Iterator, Optional, Tuple

from .image_ids import image_id_from_relative_path
from .schemas import ImageDetectionRecord

MANIFEST_SCHEMA_VERSION = 1
_HEADER_TYPE = "trackvision_detection_manifest"
_HEADER_FIELDS = {"record_type", "schema_version", "config", "config_sha256"}


class ManifestError(Exception):
    """Base class for manifest-related errors."""


class ManifestFormatError(ManifestError, ValueError):
    """Raised when a manifest is malformed or uses an unsupported schema."""


class ManifestConfigMismatchError(ManifestError, ValueError):
    """Raised when an existing manifest belongs to a different configuration."""


class ImageAlreadyCompletedError(ManifestError, ValueError):
    """Raised when appending a new record for an already successful image."""


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _freeze_json(value: Any, path: str = "settings") -> Any:
    """Validate and recursively freeze a JSON-compatible value."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite number")
        return value
    if isinstance(value, Mapping):
        frozen: Dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} keys must be strings")
            frozen[key] = _freeze_json(item, f"{path}.{key}")
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item, f"{path}[]") for item in value)
    raise TypeError(f"{path} must contain only JSON-compatible values")


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"value is not valid canonical JSON: {exc}") from exc


@dataclass(frozen=True)
class ManifestConfig:
    """Detector settings that define which results belong in one manifest.

    ``settings`` can hold additional JSON-compatible detector parameters such
    as input size, label-map version, or preprocessing settings. It is deeply
    immutable after construction. Configurations with different values must
    use different manifest files.
    """

    model_id: str
    confidence_threshold: float
    settings: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if not _is_number(self.confidence_threshold):
            raise TypeError("confidence_threshold must be a real number")
        threshold = float(self.confidence_threshold)
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError("confidence_threshold must be finite and between 0 and 1")
        if not isinstance(self.settings, Mapping):
            raise TypeError("settings must be a mapping")
        frozen = _freeze_json(self.settings)
        object.__setattr__(self, "confidence_threshold", threshold)
        object.__setattr__(self, "settings", frozen)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "confidence_threshold": self.confidence_threshold,
            "settings": _thaw_json(self.settings),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ManifestConfig":
        if not isinstance(value, Mapping):
            raise TypeError("manifest config must be a mapping")
        expected = {"model_id", "confidence_threshold", "settings"}
        actual = set(value)
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise ManifestFormatError(
                f"invalid manifest config fields; missing={missing}, unknown={extra}"
            )
        return cls(
            model_id=value["model_id"],
            confidence_threshold=value["confidence_threshold"],
            settings=value["settings"],
        )

    @property
    def fingerprint(self) -> str:
        """SHA-256 of the canonical configuration JSON."""
        encoded = _canonical_json(self.to_dict()).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class ManifestReadResult:
    """Snapshot returned by :func:`read_manifest`."""

    config: ManifestConfig
    records: Tuple[ImageDetectionRecord, ...]
    ignored_truncated_tail: bool = False

    @property
    def latest_records(self) -> dict[str, ImageDetectionRecord]:
        latest: dict[str, ImageDetectionRecord] = {}
        for record in self.records:
            latest[record.image_id] = record
        return latest

    @property
    def completed_image_ids(self) -> frozenset[str]:
        return frozenset(
            image_id
            for image_id, record in self.latest_records.items()
            if record.status == "ok"
        )

    @property
    def retryable_image_ids(self) -> frozenset[str]:
        return frozenset(
            image_id
            for image_id, record in self.latest_records.items()
            if record.status == "error"
        )

    def should_process(self, image_id: str) -> bool:
        """Return False only when the latest record for this ID succeeded."""
        record = self.latest_records.get(image_id)
        return record is None or record.status == "error"


def _header_for(config: ManifestConfig) -> dict[str, Any]:
    return {
        "record_type": _HEADER_TYPE,
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "config": config.to_dict(),
        "config_sha256": config.fingerprint,
    }


def _parse_header(value: Any) -> ManifestConfig:
    if not isinstance(value, dict):
        raise ManifestFormatError("manifest header must be a JSON object")
    actual = set(value)
    if actual != _HEADER_FIELDS:
        missing = sorted(_HEADER_FIELDS - actual)
        extra = sorted(actual - _HEADER_FIELDS)
        raise ManifestFormatError(
            f"invalid manifest header fields; missing={missing}, unknown={extra}"
        )
    if value["record_type"] != _HEADER_TYPE:
        raise ManifestFormatError("first line is not a TrackVision detection manifest header")
    version = value["schema_version"]
    if isinstance(version, bool) or not isinstance(version, int):
        raise ManifestFormatError("manifest schema_version must be an integer")
    if version != MANIFEST_SCHEMA_VERSION:
        raise ManifestFormatError(
            f"unsupported manifest schema_version {version}; "
            f"supported version is {MANIFEST_SCHEMA_VERSION}"
        )
    try:
        config = ManifestConfig.from_dict(value["config"])
    except (TypeError, ValueError) as exc:
        raise ManifestFormatError(f"invalid manifest configuration: {exc}") from exc
    if value["config_sha256"] != config.fingerprint:
        raise ManifestFormatError("manifest configuration fingerprint does not match header")
    return config


def _record_from_line(value: Any, line_number: int, config: ManifestConfig) -> ImageDetectionRecord:
    if not isinstance(value, dict):
        raise ManifestFormatError(f"manifest line {line_number} must be a JSON object")
    try:
        record = ImageDetectionRecord.from_dict(value)
    except (TypeError, ValueError, KeyError) as exc:
        raise ManifestFormatError(f"invalid image record on line {line_number}: {exc}") from exc

    if record.model_id != config.model_id:
        raise ManifestConfigMismatchError(
            f"record on line {line_number} uses model_id {record.model_id!r}, "
            f"but manifest expects {config.model_id!r}"
        )
    if record.confidence_threshold != config.confidence_threshold:
        raise ManifestConfigMismatchError(
            f"record on line {line_number} uses confidence_threshold "
            f"{record.confidence_threshold}, but manifest expects "
            f"{config.confidence_threshold}"
        )
    try:
        expected_id = image_id_from_relative_path(record.source_path)
    except (TypeError, ValueError) as exc:
        raise ManifestFormatError(
            f"invalid source_path on manifest line {line_number}: {exc}"
        ) from exc
    if record.image_id != expected_id:
        raise ManifestFormatError(
            f"image_id on line {line_number} does not match source_path"
        )
    return record


def read_manifest(
    path: os.PathLike[str] | str,
    expected_config: Optional[ManifestConfig] = None,
) -> ManifestReadResult:
    """Read and validate a manifest.

    A final line without a newline terminator is treated as an interrupted
    append and ignored. Malformed complete lines, including malformed lines
    before the last line, raise :class:`ManifestFormatError`.
    """
    manifest_path = Path(path)
    data = manifest_path.read_bytes()
    if not data:
        raise ManifestFormatError("manifest is empty")

    raw_lines = data.splitlines(keepends=True)
    ignored_tail = bool(raw_lines and not raw_lines[-1].endswith((b"\n", b"\r")))
    if ignored_tail:
        raw_lines = raw_lines[:-1]
    if not raw_lines:
        raise ManifestFormatError("manifest contains no complete header line")

    parsed: list[Any] = []
    for index, raw_line in enumerate(raw_lines, start=1):
        if not raw_line.strip():
            raise ManifestFormatError(f"manifest line {index} is blank")
        try:
            text = raw_line.decode("utf-8").rstrip("\r\n")
            parsed.append(json.loads(text))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ManifestFormatError(f"invalid JSON on manifest line {index}: {exc}") from exc

    config = _parse_header(parsed[0])
    if expected_config is not None and config != expected_config:
        raise ManifestConfigMismatchError(
            "requested detector configuration does not match the existing manifest"
        )

    records = tuple(
        _record_from_line(value, line_number, config)
        for line_number, value in enumerate(parsed[1:], start=2)
    )
    return ManifestReadResult(config=config, records=records, ignored_truncated_tail=ignored_tail)


class DetectionManifest:
    """Append-only JSONL manifest with configuration checks and resume helpers.

    Constructing the class creates a new manifest with a header if the path
    does not exist. If it already exists, its configuration and contents are
    validated. Every appended record is flushed before the method returns.
    """

    def __init__(
        self,
        path: os.PathLike[str] | str,
        config: ManifestConfig,
        *,
        create: bool = True,
    ) -> None:
        if not isinstance(config, ManifestConfig):
            raise TypeError("config must be a ManifestConfig")
        self.path = Path(path)
        self.config = config

        if not self.path.exists():
            if not create:
                raise FileNotFoundError(self.path)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            header_line = _canonical_json(_header_for(config)) + "\n"
            try:
                with self.path.open("x", encoding="utf-8", newline="\n") as handle:
                    handle.write(header_line)
                    handle.flush()
            except FileExistsError:
                # Another process created it between exists() and open().
                pass

        snapshot = read_manifest(self.path, expected_config=config)
        self._records = list(snapshot.records)
        self._latest = snapshot.latest_records
        self.ignored_truncated_tail = snapshot.ignored_truncated_tail

        # A truncated tail is safe to ignore for reading, but appending after
        # it would concatenate the next JSON record onto the invalid bytes.
        if self.ignored_truncated_tail:
            self._truncate_incomplete_tail()

    def _truncate_incomplete_tail(self) -> None:
        data = self.path.read_bytes()
        last_newline = max(data.rfind(b"\n"), data.rfind(b"\r"))
        if last_newline < 0:
            raise ManifestFormatError("manifest contains no complete header line")
        with self.path.open("r+b") as handle:
            handle.truncate(last_newline + 1)
            handle.flush()
        self.ignored_truncated_tail = False

    @property
    def records(self) -> Tuple[ImageDetectionRecord, ...]:
        """All valid records in append order, including retry history."""
        return tuple(self._records)

    @property
    def latest_records(self) -> dict[str, ImageDetectionRecord]:
        return dict(self._latest)

    @property
    def completed_image_ids(self) -> frozenset[str]:
        return frozenset(
            image_id for image_id, record in self._latest.items() if record.status == "ok"
        )

    @property
    def retryable_image_ids(self) -> frozenset[str]:
        return frozenset(
            image_id for image_id, record in self._latest.items() if record.status == "error"
        )

    def get_latest_record(self, image_id: str) -> Optional[ImageDetectionRecord]:
        return self._latest.get(image_id)

    def should_process(self, image_id: str) -> bool:
        """Return True for unseen or currently failed images; False for success."""
        record = self._latest.get(image_id)
        return record is None or record.status == "error"

    def append(
        self,
        record: ImageDetectionRecord,
        *,
        allow_successful_reprocess: bool = False,
    ) -> None:
        """Append a result and flush it to disk.

        Failed records can be followed by a retry record. A successful image
        is skipped by default; pass ``allow_successful_reprocess=True`` only
        for an intentional reprocessing run using this same configuration.
        """
        if not isinstance(record, ImageDetectionRecord):
            raise TypeError("record must be an ImageDetectionRecord")
        if record.model_id != self.config.model_id:
            raise ManifestConfigMismatchError("record model_id does not match manifest config")
        if record.confidence_threshold != self.config.confidence_threshold:
            raise ManifestConfigMismatchError(
                "record confidence_threshold does not match manifest config"
            )
        expected_id = image_id_from_relative_path(record.source_path)
        if record.image_id != expected_id:
            raise ManifestFormatError("record image_id does not match its source_path")
        if not allow_successful_reprocess and not self.should_process(record.image_id):
            raise ImageAlreadyCompletedError(
                f"image {record.image_id} already has a successful record"
            )

        line = _canonical_json(record.to_dict()) + "\n"
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line)
            handle.flush()

        self._records.append(record)
        self._latest[record.image_id] = record

    def iter_records(self) -> Iterator[ImageDetectionRecord]:
        """Iterate over all records in append order."""
        return iter(self._records)
