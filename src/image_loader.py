"""
image_loader.py - Module 1 of RacingAI.

Reads images from a directory one at a time, validates them, corrects EXIF
orientation in the reported metadata, and returns structured results plus a
summary. Corrupted or unsupported files are logged and skipped; they never stop
the run. Pixel data is never accumulated, so memory use does not grow with the
number of images.

Usage as a library:
    loader = ImageLoader("data/raw", recursive=True)
    for record in loader:          # yields ImageRecord objects lazily
        ...
    print(loader.summary.as_text())
    for failure in loader.failures:
        ...

Usage from the command line (from the RacingAI folder):
    python src/image_loader.py data/raw --recursive --deep
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, List

from PIL import Image, ImageOps

logger = logging.getLogger("racingai.image_loader")

SUPPORTED_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})
SUPPORTED_FORMATS = frozenset({"JPEG", "PNG", "WEBP"})

EXIF_ORIENTATION_TAG = 0x0112
# EXIF orientations 5-8 involve a 90-degree rotation, which swaps width/height.
_ORIENTATIONS_SWAPPING_AXES = frozenset({5, 6, 7, 8})


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #
class UnsupportedImageFormatError(ValueError):
    """The file opened, but its real format is not JPEG, PNG or WebP."""


@dataclass(frozen=True)
class ImageRecord:
    """Metadata for one successfully validated image.

    width/height are the dimensions AFTER EXIF orientation is applied.
    exif_orientation is the raw EXIF value (1 = no correction needed).
    """

    filename: str
    path: str
    width: int
    height: int
    format: str
    exif_orientation: int = 1

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class LoadFailure:
    """One image that could not be processed, and why."""

    filename: str
    path: str
    error_type: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LoadSummary:
    """Counts for one scan. files_seen == skipped + succeeded + failed."""

    files_seen: int = 0
    skipped_unsupported: int = 0
    succeeded: int = 0
    failed: int = 0

    @property
    def attempted(self) -> int:
        return self.succeeded + self.failed

    def as_text(self) -> str:
        return (
            f"files seen: {self.files_seen} | "
            f"succeeded: {self.succeeded} | "
            f"failed: {self.failed} | "
            f"skipped (unsupported extension): {self.skipped_unsupported}"
        )


# --------------------------------------------------------------------------- #
# Single-image helpers
# --------------------------------------------------------------------------- #
def _read_exif_orientation(img: Image.Image) -> int:
    """Return the EXIF orientation (1-8); 1 if missing or unreadable."""
    try:
        value = int(img.getexif().get(EXIF_ORIENTATION_TAG, 1))
    except Exception:  # malformed EXIF must not invalidate a readable image
        logger.debug(
            "Could not read EXIF orientation for %s",
            getattr(img, "filename", "<unknown>"),
        )
        return 1
    return value if 1 <= value <= 8 else 1


def inspect_image(path: os.PathLike | str, deep_validate: bool = False) -> ImageRecord:
    """Validate one image and return its metadata.

    Raises an exception if the image cannot be opened or is not a supported
    format. ImageLoader catches these per file.

    deep_validate=True fully decodes the image (one image at a time) to catch
    problems such as truncated pixel data that header checks can miss.
    """
    path = Path(path)

    # Pass 1: open, check the real format, run Pillow's integrity check.
    with Image.open(path) as img:
        fmt = img.format
        if fmt not in SUPPORTED_FORMATS:
            raise UnsupportedImageFormatError(f"unsupported image format: {fmt!r}")
        img.verify()  # leaves the image object unusable, so we reopen below

    # Pass 2: reopen to read metadata (and optionally decode fully).
    with Image.open(path) as img:
        if deep_validate:
            img.load()
        orientation = _read_exif_orientation(img)
        width, height = img.size
        if orientation in _ORIENTATIONS_SWAPPING_AXES:
            width, height = height, width
        return ImageRecord(
            filename=path.name,
            path=str(path.absolute()),
            width=width,
            height=height,
            format=fmt,
            exif_orientation=orientation,
        )


def load_oriented_image(path: os.PathLike | str) -> Image.Image:
    """Open an image and return it with EXIF orientation applied.

    The returned image is fully loaded and independent of the file. Colour mode
    is left unchanged. The caller owns it and should close it when finished.
    """
    with Image.open(path) as img:
        oriented = ImageOps.exif_transpose(img)
        oriented.load()
        return oriented


# --------------------------------------------------------------------------- #
# Directory scanning
# --------------------------------------------------------------------------- #
def _iter_files(directory: str, recursive: bool) -> Iterator[Path]:
    """Yield file paths lazily. Only one folder's entry list is held at a time."""
    try:
        with os.scandir(directory) as it:
            entries = sorted(it, key=lambda e: e.name.lower())
    except OSError as exc:
        logger.error("Cannot read directory %s: %s", directory, exc)
        return

    for entry in entries:
        try:
            if entry.is_dir(follow_symlinks=False):
                if recursive:
                    yield from _iter_files(entry.path, recursive)
            elif entry.is_file():
                yield Path(entry.path)
        except OSError as exc:
            logger.warning("Cannot access %s: %s", entry.path, exc)


class ImageLoader:
    """Lazily scans a directory and yields ImageRecord objects.

    Iterating yields only successful images. Failures are logged and collected
    in `failures`; counts are in `summary`. Both are filled in as you iterate,
    so read them after the loop. Iterating again starts a fresh scan.
    """

    def __init__(
        self,
        directory: os.PathLike | str,
        recursive: bool = False,
        deep_validate: bool = False,
    ) -> None:
        directory = os.fspath(directory)
        if not os.path.exists(directory):
            raise FileNotFoundError(f"Directory not found: {directory}")
        if not os.path.isdir(directory):
            raise NotADirectoryError(f"Not a directory: {directory}")

        self.directory = directory
        self.recursive = recursive
        self.deep_validate = deep_validate
        self._summary = LoadSummary()
        self._failures: List[LoadFailure] = []

    @property
    def summary(self) -> LoadSummary:
        return self._summary

    @property
    def failures(self) -> List[LoadFailure]:
        return list(self._failures)

    def __iter__(self) -> Iterator[ImageRecord]:
        self._summary = LoadSummary()
        self._failures = []
        logger.info(
            "Scanning %s (recursive=%s, deep_validate=%s)",
            self.directory,
            self.recursive,
            self.deep_validate,
        )

        for path in _iter_files(self.directory, self.recursive):
            self._summary.files_seen += 1

            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                self._summary.skipped_unsupported += 1
                logger.debug("Skipping unsupported file: %s", path)
                continue

            try:
                record = inspect_image(path, self.deep_validate)
            except Exception as exc:  # per-file isolation; see module notes
                self._summary.failed += 1
                self._failures.append(
                    LoadFailure(
                        filename=path.name,
                        path=str(path.absolute()),
                        error_type=type(exc).__name__,
                        message=str(exc),
                    )
                )
                logger.warning("Failed to load %s: %s: %s", path, type(exc).__name__, exc)
                logger.debug("Traceback for %s", path, exc_info=True)
                continue

            self._summary.succeeded += 1
            logger.debug("Loaded %s (%dx%d %s)", path, record.width, record.height, record.format)
            yield record

        logger.info("Finished scanning %s - %s", self.directory, self._summary.as_text())


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def configure_logging(level: str = "INFO", log_file: str | None = None) -> None:
    handlers: List[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
    )


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate images and extract metadata.")
    parser.add_argument("directory", help="Folder containing images")
    parser.add_argument("--recursive", action="store_true", help="Include subfolders")
    parser.add_argument(
        "--deep",
        action="store_true",
        help="Fully decode each image to catch truncated or corrupt pixel data",
    )
    parser.add_argument("--jsonl", help="Write one JSON metadata record per line to this file")
    parser.add_argument("--log-file", help="Also write logs to this file")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args(argv)

    configure_logging(args.log_level, args.log_file)

    try:
        loader = ImageLoader(args.directory, recursive=args.recursive, deep_validate=args.deep)
    except (FileNotFoundError, NotADirectoryError) as exc:
        logger.error("%s", exc)
        return 2

    from tqdm import tqdm  # imported here so the module itself needs only Pillow

    out = None
    if args.jsonl:
        Path(args.jsonl).parent.mkdir(parents=True, exist_ok=True)
        out = open(args.jsonl, "w", encoding="utf-8")
    try:
        for record in tqdm(loader, desc="Loading", unit="img"):
            if out:
                out.write(json.dumps(record.to_dict()) + "\n")
    finally:
        if out:
            out.close()

    print()
    print(loader.summary.as_text())
    failures = loader.failures
    if failures:
        print(f"\nFailed images (showing up to 20 of {len(failures)}):")
        for f in failures[:20]:
            print(f"  {f.path}\n    {f.error_type}: {f.message}")
        print("Full details are in the log.")
    return 0


if __name__ == "__main__":
    sys.exit(main())