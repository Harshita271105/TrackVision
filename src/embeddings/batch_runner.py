"""Sequential, resumable embedding extraction for detected image crops."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from PIL import Image

from .preprocessing import resize_and_pad
from .storage import DuplicateCropError, EmbeddingStore


_SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
_TARGET_LABELS = {"person", "motorbike"}
_CROP_NAME_PATTERN = re.compile(
    r"^(?P<image_id>.+)_det-(?P<detection_index>\d+)_(?P<label>[A-Za-z][A-Za-z0-9_-]*)$"
)


@dataclass(frozen=True)
class EmbeddingBatchError:
    crop_filename: str
    error: str


@dataclass(frozen=True)
class EmbeddingBatchSummary:
    discovered: int
    embedded: int
    skipped_existing: int
    skipped_non_target_label: int
    failed: int
    unsupported_files: int
    errors: tuple[EmbeddingBatchError, ...]

    def to_dict(self) -> dict[str, int]:
        return {
            "discovered": self.discovered,
            "embedded": self.embedded,
            "skipped_existing": self.skipped_existing,
            "skipped_non_target_label": self.skipped_non_target_label,
            "failed": self.failed,
            "unsupported_files": self.unsupported_files,
        }


def _parse_crop_filename(path: Path) -> tuple[str, str, str]:
    """Return crop_id, source image_id and label from a detection crop name."""
    match = _CROP_NAME_PATTERN.fullmatch(path.stem)
    if match is None:
        raise ValueError(
            "crop filename must end with _det-NNNN_<label>"
        )
    return path.stem, match.group("image_id"), match.group("label")


def run_embedding_batch(
    *,
    crop_dir: str | Path,
    store: EmbeddingStore,
    embedder: Any,
    recursive: bool = True,
) -> EmbeddingBatchSummary:
    """Embed target crop images sequentially, skipping committed crop IDs.

    Only ``person`` and ``motorbike`` crops are embedded. Other well-formed
    detection labels are counted as skipped_non_target_label, not failures.

    ``embedder`` must expose ``model_id`` and ``embed(PIL.Image)``. The caller
    controls model loading; this function never downloads model weights.
    One process/writer per store is supported.
    """
    root = Path(crop_dir)
    if not root.exists():
        raise FileNotFoundError(f"crop directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"crop path is not a directory: {root}")
    if not isinstance(recursive, bool):
        raise TypeError("recursive must be a bool")
    model_id = getattr(embedder, "model_id", None)
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("embedder must expose a non-empty model_id")
    if not callable(getattr(embedder, "embed", None)):
        raise TypeError("embedder must expose an embed(image) method")

    paths = sorted(
        path for path in (root.rglob("*") if recursive else root.iterdir())
        if path.is_file()
    )
    supported = [path for path in paths if path.suffix.lower() in _SUPPORTED_EXTENSIONS]
    unsupported_count = len(paths) - len(supported)

    store.initialize()
    existing_ids = {record.crop_id for record in store.records()}
    embedded = 0
    skipped = 0
    skipped_non_target = 0
    failed = 0
    errors: list[EmbeddingBatchError] = []

    for path in supported:
        try:
            crop_id, image_id, label = _parse_crop_filename(path)

            if label not in _TARGET_LABELS:
                skipped_non_target += 1
                continue

            if crop_id in existing_ids:
                skipped += 1
                continue

            with Image.open(path) as source:
                processed = resize_and_pad(source)
            vector = embedder.embed(processed)

            try:
                store.append(
                    crop_id=crop_id,
                    image_id=image_id,
                    crop_filename=path.name,
                    label=label,
                    model_id=model_id,
                    embedding=vector,
                )
            except DuplicateCropError:
                # Defensive handling for a crop committed after the initial scan.
                skipped += 1
                existing_ids.add(crop_id)
                continue

            existing_ids.add(crop_id)
            embedded += 1
        except Exception as exc:
            failed += 1
            errors.append(
                EmbeddingBatchError(
                    crop_filename=path.name,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )

    return EmbeddingBatchSummary(
        discovered=len(supported),
        embedded=embedded,
        skipped_existing=skipped,
        skipped_non_target_label=skipped_non_target,
        failed=failed,
        unsupported_files=unsupported_count,
        errors=tuple(errors),
    )
