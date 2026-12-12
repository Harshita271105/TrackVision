"""CPU RT-DETR inference adapter for TrackVision production detection."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

from PIL import Image

from .conversion import detections_from_postprocess
from .schemas import Detection

from collections.abc import Mapping

DEFAULT_MODEL_ID = "PekingU/rtdetr_r18vd"
DEFAULT_CONFIDENCE_THRESHOLD = 0.3


def _validate_threshold(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("confidence_threshold must be a real number")
    threshold = float(value)
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("confidence_threshold must be finite and between 0 and 1")
    return threshold


class RTDetrDetector:
    """A loaded RT-DETR model that returns production Detection objects.

    The model is intentionally CPU-only in this initial production adapter.
    PyTorch and Transformers are imported only by ``from_pretrained``.
    The input image must already be EXIF-corrected; its dimensions are used
    as the post-processor target size so returned boxes are in image pixels.
    """

    def __init__(
        self,
        *,
        processor: Any,
        model: Any,
        model_id: str = DEFAULT_MODEL_ID,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        torch_module: Any = None,
        device: str = "cpu",
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        threshold = _validate_threshold(confidence_threshold)
        if processor is None:
            raise TypeError("processor must not be None")
        if model is None:
            raise TypeError("model must not be None")

        self.processor = processor
        self.model = model
        self.model_id = model_id
        self.confidence_threshold = threshold
        self._torch = torch_module
        self.device = device
        self.id2label = self._read_label_map(model)

        # Keep inference behaviour explicit even for injected model instances.
        self.model.eval()
        if device != "cpu" and hasattr(self.model, "to"):
            self.model.to(device)

    @staticmethod
    def _read_label_map(model: Any) -> dict[int, str]:
        try:
            raw_mapping = model.config.id2label
        except AttributeError as exc:
            raise TypeError("model must expose config.id2label") from exc

        if not hasattr(raw_mapping, "items"):
            raise TypeError("model.config.id2label must be a mapping")

        label_map: dict[int, str] = {}
        for raw_id, label in raw_mapping.items():
            try:
                label_id = int(raw_id)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid class ID in model label map: {raw_id!r}") from exc
            if isinstance(raw_id, bool):
                raise ValueError("boolean class IDs are not valid")
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"label for class ID {label_id} must be a non-empty string")
            if label_id in label_map:
                raise ValueError(f"duplicate class ID in model label map: {label_id}")
            label_map[label_id] = label
        if not label_map:
            raise ValueError("model label map must not be empty")
        return label_map

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = DEFAULT_MODEL_ID,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        *,
        local_files_only: bool = True,
        device: str = "cpu",
    ) -> "RTDetrDetector":
        """Load the checkpoint and processor; network access is opt-in."""
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        threshold = _validate_threshold(confidence_threshold)
        if not isinstance(local_files_only, bool):
            raise TypeError("local_files_only must be a boolean")

        # Heavy dependencies are intentionally imported only when loading.
        import torch
        from transformers import RTDetrForObjectDetection, RTDetrImageProcessor

        resolved_device = device
        if resolved_device == "auto":
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"

        processor = RTDetrImageProcessor.from_pretrained(
            model_id,
            local_files_only=local_files_only,
        )
        model = RTDetrForObjectDetection.from_pretrained(
            model_id,
            local_files_only=local_files_only,
        )
        model.eval()
        return cls(
            processor=processor,
            model=model,
            model_id=model_id,
            confidence_threshold=threshold,
            torch_module=torch,
            device=resolved_device,
        )

    def detect(self, image: Image.Image) -> tuple[Detection, ...]:
        """Run inference on one EXIF-corrected Pillow image.

        The caller retains ownership of ``image``; this method does not close
        or mutate it. Returned boxes use (x1, y1, x2, y2) image pixel
        coordinates, with dimensions matching the supplied oriented image.
        """
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a Pillow Image")

        torch_module = self._torch
        if torch_module is None:
            # Dependency injection is useful for tests; normal production
            # instances receive torch from from_pretrained().
            import torch as torch_module

        width, height = image.size
        with image.convert("RGB") as rgb_image:
            inputs = self.processor(images=rgb_image, return_tensors="pt")
        if not isinstance(inputs, Mapping) or "pixel_values" not in inputs:
            raise ValueError("processor output must contain pixel_values")

        pixel_values = inputs["pixel_values"]
        if self.device != "cpu" and hasattr(pixel_values, "to"):
            pixel_values = pixel_values.to(self.device)

        with torch_module.inference_mode():
            outputs = self.model(pixel_values=pixel_values)

        target_sizes = torch_module.tensor([[height, width]])
        if self.device != "cpu" and hasattr(target_sizes, "to"):
            target_sizes = target_sizes.to(self.device)
        with torch_module.inference_mode():
            results = self.processor.post_process_object_detection(
                outputs,
                threshold=self.confidence_threshold,
                target_sizes=target_sizes,
            )

        if len(results) != 1:
            raise ValueError(
                f"expected one post-processing result for one image, got {len(results)}"
            )
        return detections_from_postprocess(results[0], self.id2label)

    def detect_batch(
        self, images: list[Image.Image] | tuple[Image.Image, ...]
    ) -> tuple[tuple[Detection, ...], ...]:
        """Run batched inference on a sequence of EXIF-corrected Pillow images."""
        if not images:
            return ()
        for img in images:
            if not isinstance(img, Image.Image):
                raise TypeError("every item in images must be a Pillow Image")

        torch_module = self._torch
        if torch_module is None:
            import torch as torch_module

        rgb_images: list[Image.Image] = []
        sizes: list[list[int]] = []
        try:
            for img in images:
                w, h = img.size
                sizes.append([h, w])
                rgb_images.append(img.convert("RGB"))

            inputs = self.processor(images=rgb_images, return_tensors="pt")
        finally:
            for rgb in rgb_images:
                rgb.close()

        if not isinstance(inputs, Mapping) or "pixel_values" not in inputs:
            raise ValueError("processor output must contain pixel_values")

        pixel_values = inputs["pixel_values"]
        if self.device != "cpu" and hasattr(pixel_values, "to"):
            pixel_values = pixel_values.to(self.device)

        with torch_module.inference_mode():
            outputs = self.model(pixel_values=pixel_values)

        target_sizes = torch_module.tensor(sizes)
        if self.device != "cpu" and hasattr(target_sizes, "to"):
            target_sizes = target_sizes.to(self.device)

        with torch_module.inference_mode():
            results = self.processor.post_process_object_detection(
                outputs,
                threshold=self.confidence_threshold,
                target_sizes=target_sizes,
            )

        if len(results) != len(images):
            raise ValueError(
                f"expected {len(images)} post-processing results, got {len(results)}"
            )
        return tuple(
            detections_from_postprocess(result, self.id2label) for result in results
        )
