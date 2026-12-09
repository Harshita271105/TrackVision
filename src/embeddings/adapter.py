"""DINOv2-based image embedding extraction."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image

DEFAULT_MODEL_ID = "facebook/dinov2-small"
DEFAULT_IMAGE_MEAN = (0.485, 0.456, 0.406)
DEFAULT_IMAGE_STD = (0.229, 0.224, 0.225)
DEFAULT_EMBEDDING_DIMENSION = 384


class DinoV2Embedder:
    """Extract L2-normalized DINOv2 Small CLS-token embeddings on CPU.

    Input images must already be 224x224, for example from resize_and_pad().
    """

    def __init__(self, model: Any, torch_module: Any, *, model_id: str = DEFAULT_MODEL_ID):
        if model is None:
            raise ValueError("model must not be None")
        if torch_module is None:
            raise ValueError("torch_module must not be None")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        self.model = model
        self.torch = torch_module
        self.model_id = model_id
        self.model.eval()

    @classmethod
    def from_pretrained(
        cls, model_id: str = DEFAULT_MODEL_ID, *, local_files_only: bool = True
    ) -> "DinoV2Embedder":
        """Load model weights; network access is opt-in."""
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if not isinstance(local_files_only, bool):
            raise TypeError("local_files_only must be a bool")
        try:
            import torch
            from transformers import AutoModel
        except ImportError as exc:
            raise ImportError("Loading DINOv2 requires torch and transformers") from exc

        model = AutoModel.from_pretrained(
            model_id, local_files_only=local_files_only
        )
        model.to("cpu")
        return cls(model, torch, model_id=model_id)

    @staticmethod
    def _validate_image(image: Image.Image) -> Image.Image:
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL.Image.Image")
        if image.size != (224, 224):
            raise ValueError("image must be 224x224; call resize_and_pad first")
        return image.convert("RGB")

    def _to_pixel_values(self, image: Image.Image):
        rgb = self._validate_image(image)
        array = np.asarray(rgb, dtype=np.float32) / 255.0
        tensor = self.torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
        mean = self.torch.tensor(
            DEFAULT_IMAGE_MEAN, dtype=self.torch.float32
        ).view(1, 3, 1, 1)
        std = self.torch.tensor(
            DEFAULT_IMAGE_STD, dtype=self.torch.float32
        ).view(1, 3, 1, 1)
        return (tensor - mean) / std

    def embed(self, image: Image.Image) -> tuple[float, ...]:
        """Return a finite, L2-normalized 384-dimensional embedding."""
        pixel_values = self._to_pixel_values(image)
        with self.torch.inference_mode():
            outputs = self.model(pixel_values=pixel_values)
            features = outputs.last_hidden_state[:, 0, :]
            features = self.torch.nn.functional.normalize(features, p=2, dim=1)

        vector = features[0].detach().cpu().numpy().astype(np.float32, copy=False)
        if vector.ndim != 1 or vector.shape[0] != DEFAULT_EMBEDDING_DIMENSION:
            raise ValueError(
                "DINOv2 Small returned unexpected embedding shape: "
                f"{tuple(vector.shape)}"
            )
        if not np.isfinite(vector).all():
            raise ValueError("embedding contains non-finite values")
        return tuple(float(value) for value in vector)

    def embed_many(
        self, images: Sequence[Image.Image]
    ) -> tuple[tuple[float, ...], ...]:
        """Embed sequentially to keep peak memory use predictable."""
        return tuple(self.embed(image) for image in images)
