"""Background Qt worker threads and EXIF-safe thumbnail rendering helpers."""

from __future__ import annotations

import threading
import traceback
from collections import OrderedDict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
from PySide6.QtCore import QSize, Qt, QThread, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap

from src.config import PipelineConfig
from src.image_loader import load_oriented_image
from src.pipeline.runner import JobCancelledError, JobProgress, run_full_job
from src.review.store import EntityState


class PipelineWorker(QThread):
    """Runs ``run_full_job`` off the Qt UI thread with progress & cancellation."""

    progress_changed = Signal(object)
    job_completed = Signal(dict)
    job_cancelled = Signal(str)
    job_failed = Signal(str)

    def __init__(
        self,
        *,
        input_dir: str | Path,
        output_dir: str | Path,
        config: PipelineConfig,
        detector: Any = None,
        ocr_adapter: Any = None,
        embedder: Any = None,
    ) -> None:
        super().__init__()
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.config = config
        self.detector = detector
        self.ocr_adapter = ocr_adapter
        self.embedder = embedder
        self.cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            result = run_full_job(
                input_dir=self.input_dir,
                output_dir=self.output_dir,
                config=self.config,
                detector=self.detector,
                ocr_adapter=self.ocr_adapter,
                embedder=self.embedder,
                progress_callback=lambda p: self.progress_changed.emit(p),
                cancel_event=self.cancel_event,
            )
            self.job_completed.emit(result)
        except JobCancelledError as exc:
            self.job_cancelled.emit(str(exc))
        except Exception as exc:
            full_traceback = traceback.format_exc()

            log_path = (
                Path(self.output_dir)
                / "diagnostics"
                / "worker_error.log"
            )

            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)

                with log_path.open("a", encoding="utf-8") as log_file:
                    log_file.write("\n" + "=" * 80 + "\n")
                    log_file.write(full_traceback)
                    log_file.write("\n")

                error_message = (
                    f"{type(exc).__name__}: {exc}\n\n"
                    f"Full traceback saved to:\n{log_path}"
                )

            except OSError as log_error:
                error_message = (
                    f"{type(exc).__name__}: {exc}\n"
                    f"Could not save traceback: {log_error}"
                )

            self.job_failed.emit(error_message)

class ThumbnailCache:
    """Bounded LRU QIcon/QPixmap thumbnail cache to keep RAM low on 30k-photo jobs."""

    def __init__(self, max_items: int = 400) -> None:
        self.max_items = max_items
        self._cache: OrderedDict[tuple[str, int, int], QPixmap] = OrderedDict()

    def clear(self) -> None:
        self._cache.clear()

    def get_pixmap(self, path: Path, width: int = 200, height: int = 140) -> QPixmap:
        key = (str(path), width, height)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        pix = load_qpixmap(path, max_width=width, max_height=height)
        self._cache[key] = pix
        while len(self._cache) > self.max_items:
            self._cache.popitem(last=False)
        return pix

    def get_icon(self, path: Path, size: QSize = QSize(180, 128)) -> QIcon:
        return QIcon(self.get_pixmap(path, size.width(), size.height()))


def pil_to_qpixmap(image: Image.Image) -> QPixmap:
    rgb = image.convert("RGB")
    try:
        data = rgb.tobytes("raw", "RGB")
        qimg = QImage(data, rgb.width, rgb.height, rgb.width * 3, QImage.Format.Format_RGB888)
        return QPixmap.fromImage(qimg.copy())
    finally:
        rgb.close()


def load_qpixmap(
    path: Path,
    *,
    max_width: int = 1280,
    max_height: int = 900,
    entities: list[EntityState] | None = None,
) -> QPixmap:
    """Load an EXIF-corrected image into a QPixmap, optionally drawing entity overlays."""
    if not path.is_file():
        placeholder = QPixmap(max(120, min(240, max_width)), max(90, min(160, max_height)))
        placeholder.fill(Qt.GlobalColor.darkGray)
        return placeholder

    with load_oriented_image(path) as img:
        rgb = img.convert("RGB")
        try:
            if entities:
                draw = ImageDraw.Draw(rgb)
                for ent in entities:
                    # Full bike+rider box (cyan), Bike box (orange), Rider box (green)
                    draw.rectangle(ent.bike_box, outline=(255, 150, 40), width=3)
                    if ent.rider_box is not None:
                        draw.rectangle(ent.rider_box, outline=(56, 189, 248), width=2)
                    tag = f"#{ent.ocr_number}" if ent.ocr_number else (ent.cluster_id or "Unsorted")
                    x1, y1 = int(ent.bike_box[0]), max(0, int(ent.bike_box[1]) - 18)
                    draw.rectangle((x1, y1, x1 + max(70, len(tag) * 9), y1 + 18), fill=(15, 23, 42))
                    draw.text((x1 + 4, y1 + 2), tag, fill=(248, 250, 252))

            rgb.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
            return pil_to_qpixmap(rgb)
        finally:
            rgb.close()
