"""Exact cosine-similarity search over stored TrackVision embeddings."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import tempfile
import uuid
from typing import Iterable, Sequence

import numpy as np

from .storage import EmbeddingRecord, EmbeddingStore


INDEX_SCHEMA_VERSION = 1
INDEX_LABELS = ("person", "motorbike")
NORMALIZATION_TOLERANCE = 1e-4


@dataclass(frozen=True)
class SimilarityResult:
    """One nearest-neighbor result; score is cosine similarity."""

    record: EmbeddingRecord
    score: float


def _load_faiss():
    try:
        import faiss
    except ImportError as exc:
        raise ImportError(
            "FAISS search requires faiss-cpu. Install it with "
            "'python -m pip install faiss-cpu'."
        ) from exc
    return faiss


class FaissEmbeddingIndex:
    """Maintain separate exact inner-product indexes for person and motorbike.

    All stored and query vectors must be L2-normalized. For normalized vectors,
    inner product equals cosine similarity. IndexFlatIP performs exact search.
    The index stores metadata mappings alongside each category index.
    """

    def __init__(self, embedding_dimension: int = 384) -> None:
        if isinstance(embedding_dimension, bool) or not isinstance(embedding_dimension, int):
            raise TypeError("embedding_dimension must be an integer")
        if embedding_dimension <= 0:
            raise ValueError("embedding_dimension must be positive")

        self.embedding_dimension = embedding_dimension
        self.model_id: str | None = None
        self._faiss = _load_faiss()
        self._indexes = {
            label: self._faiss.IndexFlatIP(embedding_dimension)
            for label in INDEX_LABELS
        }
        self._records: dict[str, list[EmbeddingRecord]] = {
            label: [] for label in INDEX_LABELS
        }

    @staticmethod
    def _validate_record(record: EmbeddingRecord, dimension: int) -> None:
        if not isinstance(record, EmbeddingRecord):
            raise TypeError("records must contain EmbeddingRecord instances")
        if record.label not in INDEX_LABELS:
            raise ValueError(f"unsupported embedding label: {record.label!r}")
        if record.embedding_dimension != dimension:
            raise ValueError(
                f"record {record.crop_id!r} has dimension "
                f"{record.embedding_dimension}; expected {dimension}"
            )
        for field in ("crop_id", "image_id", "crop_filename", "model_id"):
            value = getattr(record, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"record field {field} must be non-empty")

    def _validate_matrix(
        self,
        records: Sequence[EmbeddingRecord],
        vectors: np.ndarray | Iterable[Iterable[float]],
    ) -> np.ndarray:
        try:
            matrix = np.asarray(vectors, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError("vectors must be a numeric 2D matrix") from exc

        expected_shape = (len(records), self.embedding_dimension)
        if matrix.ndim != 2 or matrix.shape != expected_shape:
            raise ValueError(f"vectors must have shape {expected_shape}")
        if not np.isfinite(matrix).all():
            raise ValueError("vectors contain non-finite values")

        if len(records):
            norms = np.linalg.norm(matrix, axis=1)
            if not np.all(np.abs(norms - 1.0) <= NORMALIZATION_TOLERANCE):
                raise ValueError("all indexed vectors must be L2-normalized")

        return np.ascontiguousarray(matrix, dtype=np.float32)

    def build(
        self,
        records: Sequence[EmbeddingRecord],
        vectors: np.ndarray | Iterable[Iterable[float]],
    ) -> "FaissEmbeddingIndex":
        """Build both category indexes from aligned store records and vectors."""
        records = tuple(records)
        matrix = self._validate_matrix(records, vectors)

        crop_ids: set[str] = set()
        model_ids: set[str] = set()
        grouped_records = {label: [] for label in INDEX_LABELS}
        grouped_vectors = {label: [] for label in INDEX_LABELS}

        for record, vector in zip(records, matrix):
            self._validate_record(record, self.embedding_dimension)
            if record.crop_id in crop_ids:
                raise ValueError(f"duplicate crop_id: {record.crop_id}")
            crop_ids.add(record.crop_id)
            model_ids.add(record.model_id)
            grouped_records[record.label].append(record)
            grouped_vectors[record.label].append(vector)

        if len(model_ids) > 1:
            raise ValueError("cannot mix embeddings produced by different models")

        self._indexes = {}
        self._records = {}
        for label in INDEX_LABELS:
            index = self._faiss.IndexFlatIP(self.embedding_dimension)
            label_vectors = grouped_vectors[label]
            if label_vectors:
                index.add(np.ascontiguousarray(label_vectors, dtype=np.float32))
            self._indexes[label] = index
            self._records[label] = grouped_records[label]

        self.model_id = next(iter(model_ids), None)
        return self

    @classmethod
    def from_store(cls, store: EmbeddingStore) -> "FaissEmbeddingIndex":
        """Create an index from the committed vectors in an EmbeddingStore."""
        records, vectors = store.load_all()
        return cls(store.embedding_dimension).build(records, vectors)

    def search(
        self,
        query_embedding: Iterable[float],
        *,
        top_k: int = 5,
        label: str | None = None,
    ) -> tuple[SimilarityResult, ...]:
        """Return top-k nearest crops ordered by descending cosine similarity.

        Set label to ``person`` or ``motorbike`` to restrict the search.
        Without a label, results from both indexes are merged into one ranking.
        """
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be an integer")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if label is not None and label not in INDEX_LABELS:
            raise ValueError("label must be None, 'person' or 'motorbike'")

        try:
            query = np.asarray(tuple(query_embedding), dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError("query_embedding must be a numeric vector") from exc
        if query.ndim != 1 or query.shape[0] != self.embedding_dimension:
            raise ValueError(
                f"query_embedding must have shape ({self.embedding_dimension},)"
            )
        if not np.isfinite(query).all():
            raise ValueError("query_embedding contains non-finite values")

        norm = float(np.linalg.norm(query))
        if not math.isfinite(norm) or abs(norm - 1.0) > NORMALIZATION_TOLERANCE:
            raise ValueError("query_embedding must be L2-normalized")

        query_matrix = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)
        labels = (label,) if label is not None else INDEX_LABELS
        results: list[SimilarityResult] = []

        for category in labels:
            index = self._indexes[category]
            records = self._records[category]
            if index.ntotal == 0:
                continue

            requested = min(top_k, int(index.ntotal))
            scores, positions = index.search(query_matrix, requested)
            for score, position in zip(scores[0], positions[0]):
                position = int(position)
                if position < 0:
                    continue
                results.append(
                    SimilarityResult(
                        record=records[position],
                        score=float(score),
                    )
                )

        results.sort(key=lambda item: (-item.score, item.record.label, item.record.crop_id))
        return tuple(results[:top_k])

    def save(self, directory: str | Path) -> Path:
        """Persist both FAISS indexes and a versioned metadata mapping."""
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        generation = uuid.uuid4().hex
        index_entries: dict[str, dict[str, object]] = {}

        for label in INDEX_LABELS:
            filename = f"{label}-{generation}.faiss"
            destination = root / filename
            fd, temporary_name = tempfile.mkstemp(
                prefix=f".{label}-", suffix=".faiss.tmp", dir=root
            )
            os.close(fd)
            try:
                self._faiss.write_index(self._indexes[label], temporary_name)
                os.replace(temporary_name, destination)
            finally:
                if os.path.exists(temporary_name):
                    os.unlink(temporary_name)

            index_entries[label] = {
                "filename": filename,
                "records": [asdict(record) for record in self._records[label]],
            }

        payload = {
            "schema_version": INDEX_SCHEMA_VERSION,
            "index_type": "IndexFlatIP",
            "similarity": "cosine",
            "embedding_dimension": self.embedding_dimension,
            "model_id": self.model_id,
            "indexes": index_entries,
        }

        metadata_path = root / "index_metadata.json"
        fd, temporary_metadata = tempfile.mkstemp(
            prefix=".index-metadata-", suffix=".json.tmp", dir=root
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                json.dump(payload, stream, indent=2, sort_keys=True)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_metadata, metadata_path)
        finally:
            if os.path.exists(temporary_metadata):
                os.unlink(temporary_metadata)

        return metadata_path

    @classmethod
    def load(cls, directory: str | Path) -> "FaissEmbeddingIndex":
        """Load and validate a previously saved pair of category indexes."""
        root = Path(directory)
        metadata_path = root / "index_metadata.json"
        try:
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"FAISS metadata not found: {metadata_path}") from exc
        except json.JSONDecodeError as exc:
            raise ValueError("FAISS metadata is not valid JSON") from exc

        if payload.get("schema_version") != INDEX_SCHEMA_VERSION:
            raise ValueError("unsupported FAISS index metadata schema version")
        if payload.get("index_type") != "IndexFlatIP" or payload.get("similarity") != "cosine":
            raise ValueError("unsupported FAISS index type or similarity metric")

        dimension = payload.get("embedding_dimension")
        result = cls(dimension)
        model_id = payload.get("model_id")
        if model_id is not None and (not isinstance(model_id, str) or not model_id.strip()):
            raise ValueError("invalid model_id in FAISS metadata")

        entries = payload.get("indexes")
        if not isinstance(entries, dict):
            raise ValueError("FAISS metadata indexes field must be an object")

        loaded_indexes = {}
        loaded_records = {}
        for label in INDEX_LABELS:
            entry = entries.get(label)
            if not isinstance(entry, dict):
                raise ValueError(f"missing FAISS index metadata for label {label}")
            filename = entry.get("filename")
            if (
                not isinstance(filename, str)
                or not filename
                or Path(filename).name != filename
            ):
                raise ValueError(f"invalid FAISS index filename for label {label}")

            index_path = root / filename
            index = result._faiss.read_index(str(index_path))
            rows = entry.get("records")
            if not isinstance(rows, list):
                raise ValueError(f"records for label {label} must be a list")
            try:
                records = [EmbeddingRecord(**row) for row in rows]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid record metadata for label {label}") from exc

            for record in records:
                result._validate_record(record, result.embedding_dimension)
                if record.label != label:
                    raise ValueError("record label does not match its FAISS index")
                if model_id is not None and record.model_id != model_id:
                    raise ValueError("record model_id does not match index model_id")

            if index.d != result.embedding_dimension:
                raise ValueError(f"FAISS index dimension mismatch for label {label}")
            if index.ntotal != len(records):
                raise ValueError(f"FAISS index record count mismatch for label {label}")
            if index.metric_type != result._faiss.METRIC_INNER_PRODUCT:
                raise ValueError(f"FAISS index metric mismatch for label {label}")

            loaded_indexes[label] = index
            loaded_records[label] = records

        all_crop_ids = [
            record.crop_id
            for label in INDEX_LABELS
            for record in loaded_records[label]
        ]
        if len(all_crop_ids) != len(set(all_crop_ids)):
            raise ValueError("duplicate crop IDs in saved FAISS metadata")

        result._indexes = loaded_indexes
        result._records = loaded_records
        result.model_id = model_id
        return result
