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
    """Extract L2-normalized DINOv2 Small CLS-token embeddings.

    Input images must already be 224x224, for example from resize_and_pad().
    CPU inference is supported; CUDA is used only when selected and available.
    """

    def __init__(
        self,
        model: Any,
        torch_module: Any,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = "cpu",
    ):
        if model is None:
            raise ValueError("model must not be None")
        if torch_module is None:
            raise ValueError("torch_module must not be None")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if device not in ("cpu", "cuda"):
            raise ValueError("device must be 'cpu' or 'cuda'")

        self.model = model
        self.torch = torch_module
        self.model_id = model_id
        self.device = device
        self.model.eval()
        if device != "cpu" and hasattr(self.model, "to"):
            self.model.to(device)

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        local_files_only: bool = True,
        device: str = "cpu",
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
            raise ImportError(
                "Loading DINOv2 requires torch and transformers"
            ) from exc

        resolved_device = device
        if resolved_device == "auto":
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        if resolved_device not in ("cpu", "cuda"):
            raise ValueError("device must be 'auto', 'cpu', or 'cuda'")
        if resolved_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")

        model = AutoModel.from_pretrained(
            model_id, local_files_only=local_files_only
        )
        model.to(resolved_device)
        return cls(
            model, torch, model_id=model_id, device=resolved_device
        )

    @staticmethod
    def _validate_image(image: Image.Image) -> Image.Image:
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL.Image.Image")
        if image.size != (224, 224):
            raise ValueError("image must be 224x224; call resize_and_pad first")
        return image.convert("RGB")

    def _to_pixel_values(self, image: Image.Image):
        rgb = self._validate_image(image)
        try:
            array = np.asarray(rgb, dtype=np.float32).copy() / 255.0
        finally:
            rgb.close()

        tensor = self.torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
        mean = self.torch.tensor(
            DEFAULT_IMAGE_MEAN, dtype=self.torch.float32
        ).view(1, 3, 1, 1)
        std = self.torch.tensor(
            DEFAULT_IMAGE_STD, dtype=self.torch.float32
        ).view(1, 3, 1, 1)
        return (tensor - mean) / std

    @staticmethod
    def _validate_vectors(vectors: np.ndarray, expected_rows: int) -> np.ndarray:
        vectors = np.asarray(vectors, dtype=np.float32)
        expected_shape = (expected_rows, DEFAULT_EMBEDDING_DIMENSION)
        if vectors.shape != expected_shape:
            raise ValueError(
                "DINOv2 Small returned unexpected embedding shape: "
                f"{tuple(vectors.shape)}"
            )
        if not np.isfinite(vectors).all():
            raise ValueError("embedding contains non-finite values")
        return vectors

    def embed(self, image: Image.Image) -> tuple[float, ...]:
        """Return one finite, L2-normalized 384-dimensional embedding."""
        pixel_values = self._to_pixel_values(image)
        if self.device != "cpu":
            pixel_values = pixel_values.to(self.device)

        with self.torch.inference_mode():
            outputs = self.model(pixel_values=pixel_values)
            features = outputs.last_hidden_state[:, 0, :]
            features = self.torch.nn.functional.normalize(
                features, p=2, dim=1
            )

        vectors = features.detach().cpu().numpy().astype(
            np.float32, copy=False
        )
        vectors = self._validate_vectors(vectors, 1)
        return tuple(float(value) for value in vectors[0])

    def embed_many(
        self, images: Sequence[Image.Image]
    ) -> tuple[tuple[float, ...], ...]:
        """Embed sequentially to keep peak memory use predictable."""
        return tuple(self.embed(image) for image in images)

    def embed_batch(
        self,
        images: Sequence[Image.Image],
        *,
        batch_size: int = 16,
    ) -> np.ndarray:
        """Embed images in mini-batches, returning an (N, 384) float32 array."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size must be an integer")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if len(images) == 0:
            return np.empty(
                (0, DEFAULT_EMBEDDING_DIMENSION), dtype=np.float32
            )

        chunks: list[np.ndarray] = []
        mean = self.torch.tensor(
            DEFAULT_IMAGE_MEAN, dtype=self.torch.float32
        ).view(1, 3, 1, 1)
        std = self.torch.tensor(
            DEFAULT_IMAGE_STD, dtype=self.torch.float32
        ).view(1, 3, 1, 1)

        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            arrays: list[np.ndarray] = []

            for image in batch:
                rgb = self._validate_image(image)
                try:
                    arrays.append(
                        np.asarray(rgb, dtype=np.float32).copy() / 255.0
                    )
                finally:
                    rgb.close()

            batch_np = np.stack(arrays, axis=0)
            tensor = self.torch.from_numpy(batch_np).permute(0, 3, 1, 2)
            pixel_values = (tensor - mean) / std

            # Only device transfer is conditional. CPU inference must run too.
            if self.device != "cpu":
                pixel_values = pixel_values.to(self.device)

            with self.torch.inference_mode():
                outputs = self.model(pixel_values=pixel_values)
                features = outputs.last_hidden_state[:, 0, :]
                features = self.torch.nn.functional.normalize(
                    features, p=2, dim=1
                )

            vectors = features.detach().cpu().numpy().astype(
                np.float32, copy=False
            )
            vectors = self._validate_vectors(vectors, len(batch))
            chunks.append(vectors)

        return np.vstack(chunks).astype(np.float32, copy=False)
