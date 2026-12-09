"""Tests for the DINOv2 embedding adapter."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from src.embeddings import DEFAULT_EMBEDDING_DIMENSION, DEFAULT_MODEL_ID, DinoV2Embedder


class FakeModel:
    def __init__(self):
        self.eval_called = False
        self.to_device = None
        self.calls = 0

    def eval(self):
        self.eval_called = True
        return self

    def to(self, device):
        self.to_device = device
        return self

    def __call__(self, *, pixel_values):
        self.calls += 1
        self.last_pixel_values = pixel_values
        values = torch.ones((1, 2, DEFAULT_EMBEDDING_DIMENSION), dtype=torch.float32)
        return SimpleNamespace(last_hidden_state=values)


class DinoV2EmbedderTests(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()
        self.embedder = DinoV2Embedder(self.model, torch)
        self.image = Image.new("RGB", (224, 224), (128, 64, 32))

    def test_default_model_id(self):
        self.assertEqual(DEFAULT_MODEL_ID, "facebook/dinov2-small")

    def test_model_is_put_in_eval_mode(self):
        self.assertTrue(self.model.eval_called)

    def test_returns_384_dimensional_vector(self):
        self.assertEqual(len(self.embedder.embed(self.image)), 384)

    def test_embedding_is_l2_normalized(self):
        vector = np.asarray(self.embedder.embed(self.image))
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1.0, places=6)

    def test_model_receives_cpu_batch_tensor(self):
        self.embedder.embed(self.image)
        self.assertEqual(tuple(self.model.last_pixel_values.shape), (1, 3, 224, 224))
        self.assertEqual(self.model.last_pixel_values.device.type, "cpu")

    def test_model_is_called_once_per_image(self):
        self.embedder.embed(self.image)
        self.assertEqual(self.model.calls, 1)

    def test_rejects_non_pil_input(self):
        with self.assertRaises(TypeError):
            self.embedder.embed("not an image")

    def test_rejects_wrong_image_size(self):
        with self.assertRaises(ValueError):
            self.embedder.embed(Image.new("RGB", (100, 100)))

    def test_converts_grayscale_input_to_rgb(self):
        self.assertEqual(len(self.embedder.embed(Image.new("L", (224, 224)))), 384)

    def test_embed_many_is_sequential(self):
        vectors = self.embedder.embed_many([self.image, self.image])
        self.assertEqual(len(vectors), 2)
        self.assertEqual(self.model.calls, 2)

    def test_rejects_missing_model(self):
        with self.assertRaises(ValueError):
            DinoV2Embedder(None, torch)

    def test_rejects_invalid_model_id(self):
        with self.assertRaises(ValueError):
            DinoV2Embedder(self.model, torch, model_id=" ")

    def test_rejects_wrong_output_dimension(self):
        class WrongDimensionModel(FakeModel):
            def __call__(self, *, pixel_values):
                return SimpleNamespace(
                    last_hidden_state=torch.ones((1, 2, 128), dtype=torch.float32)
                )
        embedder = DinoV2Embedder(WrongDimensionModel(), torch)
        with self.assertRaises(ValueError):
            embedder.embed(self.image)


if __name__ == "__main__":
    unittest.main()
