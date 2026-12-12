
"""EasyOCR adapter for offline race-number recognition."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image

from .schemas import OCRTextRegion


DEFAULT_LANGUAGES = ("en",)


class EasyOCRAdapter:
    """Run EasyOCR on CPU and return validated text regions."""

    def __init__(
        self,
        reader: Any = None,
        *,
        languages: Sequence[str] = DEFAULT_LANGUAGES,
        model_storage_directory: str | Path | None = None,
        download_enabled: bool = False,
        gpu: bool = False,
        reader_factory: Callable[..., Any] | None = None,
    ) -> None:
        if reader is not None and reader_factory is not None:
            raise ValueError("provide reader or reader_factory, not both")

        if not languages or any(
            not isinstance(language, str) or not language.strip()
            for language in languages
        ):
            raise ValueError("languages must contain non-empty language codes")

        if not isinstance(download_enabled, bool):
            raise TypeError("download_enabled must be a bool")
        if not isinstance(gpu, bool):
            raise TypeError("gpu must be a bool")

        self.languages = tuple(languages)
        self.model_storage_directory = (
            Path(model_storage_directory)
            if model_storage_directory is not None
            else None
        )
        self.download_enabled = download_enabled
        self.gpu = gpu
        self._reader = reader
        self._reader_factory = reader_factory

    @classmethod
    def from_local_weights(
        cls,
        model_storage_directory: str | Path,
        *,
        languages: Sequence[str] = DEFAULT_LANGUAGES,
        gpu: bool = False,
    ) -> "EasyOCRAdapter":
        """Configure an adapter that uses existing local weights only."""
        directory = Path(model_storage_directory)

        if not directory.is_dir():
            raise FileNotFoundError(
                f"OCR model directory does not exist: {directory}"
            )

        return cls(
            languages=languages,
            model_storage_directory=directory,
            download_enabled=False,
            gpu=gpu,
        )

    def _get_reader(self) -> Any:
        """Initialize the OCR reader only when first needed."""
        if self._reader is not None:
            return self._reader

        if self._reader_factory is not None:
            self._reader = self._reader_factory(
                self.languages,
                gpu=self.gpu,
                model_storage_directory=(
                    str(self.model_storage_directory)
                    if self.model_storage_directory is not None
                    else None
                ),
                download_enabled=self.download_enabled,
            )
            return self._reader

        try:
            import easyocr
        except ImportError as exc:
            raise ImportError(
                "EasyOCR is required. Install easyocr==1.7.2."
            ) from exc

        self._reader = easyocr.Reader(
            list(self.languages),
            gpu=self.gpu,
            model_storage_directory=(
                str(self.model_storage_directory)
                if self.model_storage_directory is not None
                else None
            ),
            download_enabled=self.download_enabled,
        )
        return self._reader

    @staticmethod
    def _validate_image(image: Image.Image) -> np.ndarray:
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL.Image.Image")

        rgb = image.convert("RGB")
        return np.asarray(rgb)

    def read_text(self, image: Image.Image) -> tuple[OCRTextRegion, ...]:
        """Recognize text regions in one image crop."""
        image_array = self._validate_image(image)
        reader = self._get_reader()

        raw_results = reader.readtext(image_array)

        if not isinstance(raw_results, (list, tuple)):
            raise TypeError("EasyOCR output must be a list or tuple")

        regions = []

        for result in raw_results:
            if not isinstance(result, (list, tuple)) or len(result) != 3:
                raise ValueError("invalid EasyOCR result format")

            box, text, confidence = result

            regions.append(
                OCRTextRegion(
                    text=text,
                    confidence=confidence,
                    box=box,
                )
            )

        return tuple(regions)
