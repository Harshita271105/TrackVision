"""Crash-tolerant, append-only storage for image embeddings."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Iterable

import numpy as np


_CROP_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
_ALLOWED_LABELS = {"person", "motorbike"}


class EmbeddingStoreError(Exception):
    """Base exception for embedding-store failures."""


class DuplicateCropError(EmbeddingStoreError):
    """Raised when a crop ID is already present in the store."""


class InvalidEmbeddingError(EmbeddingStoreError):
    """Raised when an embedding is malformed or not normalized."""


@dataclass(frozen=True)
class EmbeddingRecord:
    crop_id: str
    image_id: str
    crop_filename: str
    label: str
    model_id: str
    embedding_dimension: int
    vector_file: str
    l2_norm: float


class EmbeddingStore:
    """Append-only store using one .npy file per vector and a JSONL index.

    Commit order is deliberate:
      1. Write vector to a temporary file, fsync, then atomically replace.
      2. Append and fsync the JSONL metadata record.

    Metadata is authoritative. A crash between these steps can leave an
    unreferenced vector file, which is ignored and can safely be overwritten
    when that crop is retried. Only one writer should use a store at a time.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        embedding_dimension: int = 384,
        normalization_tolerance: float = 1e-4,
    ) -> None:
        if isinstance(embedding_dimension, bool) or not isinstance(embedding_dimension, int):
            raise TypeError("embedding_dimension must be an integer")
        if embedding_dimension <= 0:
            raise ValueError("embedding_dimension must be positive")
        if (
            isinstance(normalization_tolerance, bool)
            or not isinstance(normalization_tolerance, (int, float))
            or not math.isfinite(float(normalization_tolerance))
            or normalization_tolerance <= 0
        ):
            raise ValueError("normalization_tolerance must be a finite positive number")

        self.root = Path(root)
        self.vectors_dir = self.root / "vectors"
        self.metadata_path = self.root / "metadata.jsonl"
        self.embedding_dimension = embedding_dimension
        self.normalization_tolerance = float(normalization_tolerance)

    def initialize(self) -> None:
        self.vectors_dir.mkdir(parents=True, exist_ok=True)
        self.root.mkdir(parents=True, exist_ok=True)
        if not self.metadata_path.exists():
            self.metadata_path.touch()

    @staticmethod
    def _validate_text(value: str, field: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string")
        return value

    def _validate_embedding(self, embedding: Iterable[float]) -> np.ndarray:
        try:
            vector = np.asarray(tuple(embedding), dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise InvalidEmbeddingError("embedding must be a numeric iterable") from exc

        if vector.ndim != 1 or vector.shape[0] != self.embedding_dimension:
            raise InvalidEmbeddingError(
                f"embedding must have shape ({self.embedding_dimension},)"
            )
        if not np.isfinite(vector).all():
            raise InvalidEmbeddingError("embedding contains non-finite values")

        norm = float(np.linalg.norm(vector))
        if not math.isfinite(norm) or abs(norm - 1.0) > self.normalization_tolerance:
            raise InvalidEmbeddingError(
                f"embedding must be L2-normalized; received norm {norm:.8f}"
            )
        return vector

    def _read_records(self, *, recover_truncated_tail: bool) -> list[EmbeddingRecord]:
        self.initialize()
        raw = self.metadata_path.read_bytes()
        if raw and not raw.endswith(b"\n"):
            if not recover_truncated_tail:
                raise EmbeddingStoreError("metadata has an unterminated final line")
            last_newline = raw.rfind(b"\n")
            valid_end = last_newline + 1 if last_newline >= 0 else 0
            with self.metadata_path.open("r+b") as stream:
                stream.truncate(valid_end)
                stream.flush()
                os.fsync(stream.fileno())
            raw = raw[:valid_end]

        records: list[EmbeddingRecord] = []
        seen: set[str] = set()
        for line_number, line in enumerate(raw.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                record = EmbeddingRecord(**payload)
            except (json.JSONDecodeError, TypeError) as exc:
                raise EmbeddingStoreError(
                    f"invalid metadata at line {line_number}"
                ) from exc
            if record.crop_id in seen:
                raise EmbeddingStoreError(
                    f"duplicate crop_id in metadata: {record.crop_id}"
                )
            seen.add(record.crop_id)
            records.append(record)
        return records

    def records(self, *, recover_truncated_tail: bool = True) -> tuple[EmbeddingRecord, ...]:
        """Return committed records, optionally discarding an incomplete tail."""
        return tuple(self._read_records(recover_truncated_tail=recover_truncated_tail))

    def append(
        self,
        *,
        crop_id: str,
        image_id: str,
        crop_filename: str,
        label: str,
        model_id: str,
        embedding: Iterable[float],
    ) -> EmbeddingRecord:
        """Persist one normalized crop embedding and its metadata."""
        crop_id = self._validate_text(crop_id, "crop_id")
        if not _CROP_ID_PATTERN.fullmatch(crop_id):
            raise ValueError("crop_id may contain only letters, digits, '.', '_' and '-'")
        image_id = self._validate_text(image_id, "image_id")
        crop_filename = self._validate_text(crop_filename, "crop_filename")
        model_id = self._validate_text(model_id, "model_id")
        if label not in _ALLOWED_LABELS:
            raise ValueError("label must be 'person' or 'motorbike'")

        vector = self._validate_embedding(embedding)
        existing = self._read_records(recover_truncated_tail=True)
        if any(record.crop_id == crop_id for record in existing):
            raise DuplicateCropError(f"crop_id already exists: {crop_id}")

        self.vectors_dir.mkdir(parents=True, exist_ok=True)
        self.root.mkdir(parents=True, exist_ok=True)
        vector_filename = f"{crop_id}.npy"
        vector_path = self.vectors_dir / vector_filename

        temp_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", suffix=".npy.tmp", dir=self.vectors_dir, delete=False
            ) as temp:
                temp_name = temp.name
                np.save(temp, vector, allow_pickle=False)
                temp.flush()
                os.fsync(temp.fileno())
            os.replace(temp_name, vector_path)
            temp_name = None
        finally:
            if temp_name is not None:
                try:
                    os.unlink(temp_name)
                except FileNotFoundError:
                    pass

        record = EmbeddingRecord(
            crop_id=crop_id,
            image_id=image_id,
            crop_filename=crop_filename,
            label=label,
            model_id=model_id,
            embedding_dimension=self.embedding_dimension,
            vector_file=f"vectors/{vector_filename}",
            l2_norm=float(np.linalg.norm(vector)),
        )
        line = json.dumps(asdict(record), sort_keys=True, separators=(",", ":")) + "\n"
        with self.metadata_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())
        return record

    def load_vector(self, record: EmbeddingRecord) -> np.ndarray:
        """Load one vector referenced by a committed metadata record."""
        relative = Path(record.vector_file)
        if relative.is_absolute() or ".." in relative.parts:
            raise EmbeddingStoreError("unsafe vector_file path in metadata")
        path = self.root / relative
        vector = np.load(path, allow_pickle=False)
        if vector.dtype != np.float32 or vector.shape != (self.embedding_dimension,):
            raise EmbeddingStoreError(f"invalid stored vector: {record.vector_file}")
        if not np.isfinite(vector).all():
            raise EmbeddingStoreError(f"non-finite stored vector: {record.vector_file}")
        return vector

    def load_all(self) -> tuple[tuple[EmbeddingRecord, ...], np.ndarray]:
        """Load committed metadata and vectors in matching order."""
        records = self.records()
        if not records:
            return records, np.empty((0, self.embedding_dimension), dtype=np.float32)
        vectors = np.stack([self.load_vector(record) for record in records]).astype(
            np.float32, copy=False
        )
        return records, vectors
