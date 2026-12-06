"""
probe_output.py - helpers for naming and saving the probe's output images (Stage 3B).

auto_display_scale and build_output_path are pure; save_image does the file I/O.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Union

from PIL import Image

PathLike = Union[str, Path]


def auto_display_scale(width: int, height: int, target_long_side: int = 800) -> float:
    """Factor that enlarges a small image so its long side reaches target_long_side.

    Never shrinks: images already at or above the target get 1.0. This is for
    display only; detection coordinates are always in original pixels.
    """
    if width < 1 or height < 1:
        raise ValueError(f"image size must be positive, got {width}x{height}")
    if target_long_side < 1:
        raise ValueError(f"target_long_side must be at least 1, got {target_long_side}")
    return max(1.0, target_long_side / max(width, height))


def build_output_path(
    output_dir: PathLike,
    image_path: PathLike,
    threshold: float,
    prefix: str = "rtdetr_probe",
    suffix: str = ".png",
) -> Path:
    """Build e.g. output/rtdetr_probe_race_01_thr0.30.png (nothing is created).

    Only the file stem of image_path is used, with unsafe characters replaced by
    underscores. Two inputs with the same stem and different extensions would
    share a name.
    """
    if not suffix.startswith("."):
        raise ValueError(f"suffix must start with '.', got {suffix!r}")
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(image_path).stem).strip("_") or "image"
    return Path(output_dir) / f"{prefix}_{stem}_thr{threshold:.2f}{suffix}"


def save_image(image: Image.Image, path: PathLike) -> Path:
    """Save the image (format chosen by the file extension), creating folders.

    An existing file at that path is overwritten. Returns the path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path