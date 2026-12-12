"""Multi-region feature extraction (bike, livery, helmet, suit, color) and scalable storage."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image

from src.association.bike_rider import BikeEntity, crop_box_from_image
from .adapter import DEFAULT_EMBEDDING_DIMENSION
from .preprocessing import resize_and_pad

COLOR_SIGNATURE_DIM = 48


def compute_hsv_color_signature(
    livery_crop: Image.Image,
    helmet_crop: Image.Image | None = None,
    suit_crop: Image.Image | None = None,
) -> np.ndarray:
    """Compute a 48-dim L2-normalized HSV color signature across livery, helmet, and suit.

    16 hue+saturation bins for livery, 16 for helmet (or zeros), 16 for suit (or zeros),
    weighted and L2-normalized. Focuses on saturated chromatic colors while keeping
    value (brightness) bins for black/white differentiation.
    """

    def _hist_16(img: Image.Image | None) -> np.ndarray:
        if img is None:
            return np.zeros(16, dtype=np.float32)
        arr = np.asarray(img.convert("RGB"))
        if arr.size == 0:
            return np.zeros(16, dtype=np.float32)
        small = cv2.resize(arr, (48, 48), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
        # 12 hue bins for chromatic pixels (S >= 45, V >= 40) + 4 grayscale value bins.
        h_chan = hsv[:, :, 0]  # 0..179 in OpenCV
        s_chan = hsv[:, :, 1]
        v_chan = hsv[:, :, 2]

        chromatic_mask = (s_chan >= 45) & (v_chan >= 40)
        achromatic_mask = ~chromatic_mask

        vec = np.zeros(16, dtype=np.float32)
        if np.any(chromatic_mask):
            h_bins = np.clip((h_chan[chromatic_mask].astype(np.int32) * 12) // 180, 0, 11)
            vec[:12] = np.bincount(h_bins, minlength=12).astype(np.float32)
        if np.any(achromatic_mask):
            v_bins = np.clip((v_chan[achromatic_mask].astype(np.int32) * 4) // 256, 0, 3)
            vec[12:16] = np.bincount(v_bins, minlength=4).astype(np.float32)

        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return vec

    liv = _hist_16(livery_crop) * 1.2
    hel = _hist_16(helmet_crop) * 0.9
    sui = _hist_16(suit_crop) * 0.9
    combined = np.concatenate([liv, hel, sui]).astype(np.float32)
    norm = float(np.linalg.norm(combined))
    if norm > 1e-8:
        combined /= norm
    else:
        combined[12] = 1.0
    return combined


@dataclass(frozen=True)
class EntityFeatureRecord:
    """Metadata for one entity row in EntityFeatureStore."""

    row_index: int
    entity_id: str
    image_id: str
    source_path: str
    model_id: str
    has_helmet: bool
    has_suit: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EntityFeatureRecord":
        return cls(
            row_index=int(data["row_index"]),
            entity_id=str(data["entity_id"]),
            image_id=str(data["image_id"]),
            source_path=str(data["source_path"]),
            model_id=str(data["model_id"]),
            has_helmet=bool(data["has_helmet"]),
            has_suit=bool(data["has_suit"]),
        )


@dataclass
class EntityFeatureMatrices:
    """Loaded contiguous feature arrays aligned with EntityFeatureRecord tuples."""

    records: tuple[EntityFeatureRecord, ...]
    full: np.ndarray
    livery: np.ndarray
    helmet: np.ndarray
    suit: np.ndarray
    color: np.ndarray
    has_helmet: np.ndarray
    has_suit: np.ndarray


class EntityFeatureStore:
    """Crash-tolerant append-only binary feature store for 30,000+ bike entities.

    Commits vector data to flat float32 binary files first, then appends the
    authoritative JSONL metadata row. Any incomplete tail after a crash is
    automatically truncated on initialization.
    """

    _STREAMS = (
        ("full", DEFAULT_EMBEDDING_DIMENSION),
        ("livery", DEFAULT_EMBEDDING_DIMENSION),
        ("helmet", DEFAULT_EMBEDDING_DIMENSION),
        ("suit", DEFAULT_EMBEDDING_DIMENSION),
        ("color", COLOR_SIGNATURE_DIM),
    )

    def __init__(
        self,
        root: str | Path,
        *,
        embedding_dimension: int = DEFAULT_EMBEDDING_DIMENSION,
    ) -> None:
        self.root = Path(root)
        self.embedding_dimension = int(embedding_dimension)
        self.meta_path = self.root / "features_meta.jsonl"
        self._dims = {
            "full": self.embedding_dimension,
            "livery": self.embedding_dimension,
            "helmet": self.embedding_dimension,
            "suit": self.embedding_dimension,
            "color": COLOR_SIGNATURE_DIM,
        }

    def _stream_path(self, name: str) -> Path:
        return self.root / f"{name}.f32"

    def initialize(self) -> list[EntityFeatureRecord]:
        self.root.mkdir(parents=True, exist_ok=True)
        if not self.meta_path.exists():
            self.meta_path.touch()

        raw = self.meta_path.read_bytes()
        if raw and not raw.endswith(b"\n"):
            last_nl = raw.rfind(b"\n")
            valid_end = last_nl + 1 if last_nl >= 0 else 0
            with self.meta_path.open("r+b") as handle:
                handle.truncate(valid_end)
                handle.flush()
                os.fsync(handle.fileno())
            raw = raw[:valid_end]

        records: list[EntityFeatureRecord] = []
        for idx, line in enumerate(raw.splitlines()):
            if not line.strip():
                continue
            rec = EntityFeatureRecord.from_dict(json.loads(line))
            if rec.row_index != idx:
                raise ValueError(
                    f"Corrupt feature store row_index {rec.row_index} != {idx}"
                )
            records.append(rec)

        committed = len(records)
        for name, dim in self._dims.items():
            spath = self._stream_path(name)
            expected_bytes = committed * dim * 4
            if not spath.exists():
                if committed > 0:
                    raise FileNotFoundError(
                        f"Missing feature stream {spath} for {committed} committed records"
                    )
                spath.touch()
            else:
                size = spath.stat().st_size
                if size < expected_bytes:
                    raise ValueError(
                        f"Feature stream {spath} truncated ({size} < {expected_bytes})"
                    )
                if size > expected_bytes:
                    with spath.open("r+b") as handle:
                        handle.truncate(expected_bytes)
                        handle.flush()
                        os.fsync(handle.fileno())

        return records

    def committed_entity_ids(self) -> set[str]:
        return {rec.entity_id for rec in self.initialize()}

    def append_batch(
        self,
        records_meta: Sequence[tuple[BikeEntity, str, bool, bool]],
        *,
        full_vectors: np.ndarray,
        livery_vectors: np.ndarray,
        helmet_vectors: np.ndarray,
        suit_vectors: np.ndarray,
        color_vectors: np.ndarray,
    ) -> tuple[EntityFeatureRecord, ...]:
        """Atomically append a batch of entity features to binary streams + JSONL."""
        count = len(records_meta)
        if count == 0:
            return ()

        existing = self.initialize()
        existing_ids = {r.entity_id for r in existing}
        start_row = len(existing)

        arrays = {
            "full": np.asarray(full_vectors, dtype=np.float32),
            "livery": np.asarray(livery_vectors, dtype=np.float32),
            "helmet": np.asarray(helmet_vectors, dtype=np.float32),
            "suit": np.asarray(suit_vectors, dtype=np.float32),
            "color": np.asarray(color_vectors, dtype=np.float32),
        }
        for name, arr in arrays.items():
            expected_shape = (count, self._dims[name])
            if arr.shape != expected_shape:
                raise ValueError(f"{name} batch shape {arr.shape} != {expected_shape}")
            if not np.isfinite(arr).all():
                raise ValueError(f"{name} batch contains non-finite values")

        for entity, _, _, _ in records_meta:
            if entity.entity_id in existing_ids:
                raise ValueError(f"Duplicate entity_id in batch: {entity.entity_id}")

        # 1. Write binary vector payloads first and fsync.
        for name, arr in arrays.items():
            spath = self._stream_path(name)
            with spath.open("ab") as handle:
                handle.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())
                handle.flush()
                os.fsync(handle.fileno())

        # 2. Commit metadata records in JSONL.
        new_records: list[EntityFeatureRecord] = []
        lines: list[str] = []
        for offset, (entity, model_id, has_helmet, has_suit) in enumerate(records_meta):
            rec = EntityFeatureRecord(
                row_index=start_row + offset,
                entity_id=entity.entity_id,
                image_id=entity.image_id,
                source_path=entity.source_path,
                model_id=model_id,
                has_helmet=has_helmet,
                has_suit=has_suit,
            )
            new_records.append(rec)
            lines.append(
                json.dumps(rec.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"
            )

        with self.meta_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.writelines(lines)
            handle.flush()
            os.fsync(handle.fileno())

        return tuple(new_records)

    def load_all(self) -> EntityFeatureMatrices:
        """Load committed metadata and feature matrices."""
        records = tuple(self.initialize())
        n = len(records)
        if n == 0:
            return EntityFeatureMatrices(
                records=(),
                full=np.empty((0, self.embedding_dimension), dtype=np.float32),
                livery=np.empty((0, self.embedding_dimension), dtype=np.float32),
                helmet=np.empty((0, self.embedding_dimension), dtype=np.float32),
                suit=np.empty((0, self.embedding_dimension), dtype=np.float32),
                color=np.empty((0, COLOR_SIGNATURE_DIM), dtype=np.float32),
                has_helmet=np.empty((0,), dtype=bool),
                has_suit=np.empty((0,), dtype=bool),
            )

        loaded: dict[str, np.ndarray] = {}
        for name, dim in self._dims.items():
            raw = self._stream_path(name).read_bytes()
            arr = np.frombuffer(raw, dtype="<f4", count=n * dim).reshape(n, dim).astype(
                np.float32, copy=True
            )
            loaded[name] = arr

        return EntityFeatureMatrices(
            records=records,
            full=loaded["full"],
            livery=loaded["livery"],
            helmet=loaded["helmet"],
            suit=loaded["suit"],
            color=loaded["color"],
            has_helmet=np.asarray([r.has_helmet for r in records], dtype=bool),
            has_suit=np.asarray([r.has_suit for r in records], dtype=bool),
        )


def _embed_crops(
    embedder: Any, crops: Sequence[Image.Image], batch_size: int
) -> np.ndarray:
    """Use embed_batch when available, otherwise fall back to embed()."""
    if not crops:
        dim = getattr(embedder, "embedding_dimension", DEFAULT_EMBEDDING_DIMENSION)
        return np.empty((0, dim), dtype=np.float32)

    prepared: list[Image.Image] = []
    try:
        for crop in crops:
            prepared.append(resize_and_pad(crop))
        if callable(getattr(embedder, "embed_batch", None)):
            return np.asarray(
                embedder.embed_batch(prepared, batch_size=batch_size),
                dtype=np.float32,
            )
        vectors = [embedder.embed(img) for img in prepared]
        return np.asarray(vectors, dtype=np.float32)
    finally:
        for p in prepared:
            p.close()


def extract_entity_features_for_image(
    oriented_image: Image.Image,
    entities: Sequence[BikeEntity],
    embedder: Any,
    *,
    batch_size: int = 16,
    embedding_dimension: int = DEFAULT_EMBEDDING_DIMENSION,
) -> tuple[
    list[tuple[BikeEntity, str, bool, bool]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Extract full, livery, helmet, suit, and color features for all entities in one image."""
    model_id = str(getattr(embedder, "model_id", "unknown"))
    if not entities:
        empty_e = np.empty((0, embedding_dimension), dtype=np.float32)
        empty_c = np.empty((0, COLOR_SIGNATURE_DIM), dtype=np.float32)
        return [], empty_e, empty_e, empty_e, empty_e, empty_c

    crops_to_embed: list[Image.Image] = []
    # Keep track of slot indices into `crops_to_embed` for batched inference.
    slots: list[tuple[int, int, int | None, int | None]] = []
    color_rows: list[np.ndarray] = []
    meta_rows: list[tuple[BikeEntity, str, bool, bool]] = []

    try:
        for entity in entities:
            full_crop = crop_box_from_image(oriented_image, entity.full_box, min_size=4)
            if full_crop is None:
                full_crop = oriented_image.convert("RGB")
            livery_crop = crop_box_from_image(oriented_image, entity.livery_box, min_size=4)
            if livery_crop is None:
                livery_crop = full_crop.copy()

            helmet_crop = (
                crop_box_from_image(oriented_image, entity.helmet_box, min_size=8)
                if entity.helmet_box is not None
                else None
            )
            suit_crop = (
                crop_box_from_image(oriented_image, entity.suit_box, min_size=8)
                if entity.suit_box is not None
                else None
            )

            color_rows.append(
                compute_hsv_color_signature(livery_crop, helmet_crop, suit_crop)
            )

            full_idx = len(crops_to_embed)
            crops_to_embed.append(full_crop)
            liv_idx = len(crops_to_embed)
            crops_to_embed.append(livery_crop)

            hel_idx: int | None = None
            if helmet_crop is not None:
                hel_idx = len(crops_to_embed)
                crops_to_embed.append(helmet_crop)

            suit_idx: int | None = None
            if suit_crop is not None:
                suit_idx = len(crops_to_embed)
                crops_to_embed.append(suit_crop)

            slots.append((full_idx, liv_idx, hel_idx, suit_idx))
            meta_rows.append(
                (entity, model_id, hel_idx is not None, suit_idx is not None)
            )

        all_vecs = _embed_crops(embedder, crops_to_embed, batch_size=batch_size)
    finally:
        for c in crops_to_embed:
            c.close()

    n = len(entities)
    full_mat = np.zeros((n, embedding_dimension), dtype=np.float32)
    liv_mat = np.zeros((n, embedding_dimension), dtype=np.float32)
    hel_mat = np.zeros((n, embedding_dimension), dtype=np.float32)
    suit_mat = np.zeros((n, embedding_dimension), dtype=np.float32)

    for row_i, (fi, li, hi, si) in enumerate(slots):
        full_mat[row_i] = all_vecs[fi]
        liv_mat[row_i] = all_vecs[li]
        if hi is not None:
            hel_mat[row_i] = all_vecs[hi]
        if si is not None:
            suit_mat[row_i] = all_vecs[si]

    color_mat = np.vstack(color_rows).astype(np.float32, copy=False)
    return meta_rows, full_mat, liv_mat, hel_mat, suit_mat, color_mat
