"""Deterministic image identifiers derived from dataset-relative paths.

Image IDs intentionally depend on the normalized relative path, not file
contents or the absolute location of the dataset. Renaming or moving a file
within the dataset therefore changes its ID; moving the entire dataset does
not.
"""

from __future__ import annotations

import hashlib
import posixpath
import unicodedata
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Union

PathLike = Union[str, Path]


def normalize_relative_path(relative_path: PathLike) -> str:
    """Return a canonical POSIX-style dataset-relative path.

    Both slash styles are accepted as input. Absolute paths, drive-qualified
    paths, parent traversal, empty paths, and NUL bytes are rejected.
    Unicode is normalized to NFC so visually equivalent names hash equally.
    """
    raw = str(relative_path)
    if not raw or "\x00" in raw:
        raise ValueError("relative_path must be a non-empty path without NUL bytes")

    slash_path = raw.replace("\\", "/")
    posix = PurePosixPath(slash_path)
    windows = PureWindowsPath(raw)
    if posix.is_absolute() or windows.is_absolute() or windows.drive:
        raise ValueError(f"absolute or drive-qualified paths are not allowed: {raw!r}")

    # Reject traversal before normalization; normalizing first could hide it.
    components = slash_path.split("/")
    if any(component == ".." for component in components):
        raise ValueError(f"parent-directory traversal is not allowed: {raw!r}")

    normalized = posixpath.normpath(slash_path)
    if normalized in ("", ".", "..") or normalized.startswith("../"):
        raise ValueError(f"path must identify a file below the dataset root: {raw!r}")

    normalized = unicodedata.normalize("NFC", normalized)
    # PurePosixPath also collapses redundant separators and '.' components.
    normalized = PurePosixPath(normalized).as_posix()
    if normalized in ("", "."):
        raise ValueError(f"path must identify a file below the dataset root: {raw!r}")
    return normalized


def image_id_from_relative_path(relative_path: PathLike) -> str:
    """Return the lowercase 64-character SHA-256 ID for a relative path."""
    canonical = normalize_relative_path(relative_path)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def image_id_for_path(image_path: PathLike, dataset_root: PathLike) -> str:
    """Return an image ID for *image_path* contained beneath *dataset_root*.

    Paths are resolved before the containment check, so an existing symlink
    that resolves outside the dataset root is rejected. The file need not
    exist, which allows IDs to be calculated before an image is opened.
    """
    image = Path(image_path).expanduser().resolve(strict=False)
    root = Path(dataset_root).expanduser().resolve(strict=False)
    try:
        relative = image.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"image_path must be inside dataset_root: {image_path!s}"
        ) from exc
    return image_id_from_relative_path(relative)
