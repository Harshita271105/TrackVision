"""Tests for multi-region features and crash-tolerant EntityFeatureStore."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.association import BikeEntity
from src.embeddings.multi_region import (
    COLOR_SIGNATURE_DIM,
    EntityFeatureStore,
    compute_hsv_color_signature,
    extract_entity_features_for_image,
)


class DeterministicFakeEmbedder:
    model_id = "fake-dinov2"

    def embed_batch(self, images, batch_size=16):
        vecs = []
        for img in images:
            arr = np.asarray(img, dtype=np.float32)
            mean_rgb = arr.mean(axis=(0, 1))
            v = np.zeros(384, dtype=np.float32)
            v[:3] = mean_rgb + 1.0
            v /= np.linalg.norm(v)
            vecs.append(v)
        return np.vstack(vecs).astype(np.float32)


def _entity(idx: int, has_rider: bool = True) -> BikeEntity:
    return BikeEntity(
        entity_id=f"{idx:064x}",
        image_id=f"{(idx + 10):064x}",
        source_path=f"img_{idx}.jpg",
        entity_index=0,
        bike_detection_index=0,
        rider_detection_index=1 if has_rider else None,
        bike_box=(10, 40, 150, 150),
        rider_box=(40, 5, 120, 120) if has_rider else None,
        full_box=(10, 5, 150, 150),
        livery_box=(20, 45, 140, 135),
        helmet_box=(55, 5, 105, 45) if has_rider else None,
        suit_box=(45, 35, 115, 95) if has_rider else None,
        ocr_boxes=((10, 40, 150, 150),),
        bike_score=0.9,
        rider_score=0.8 if has_rider else None,
        association_score=0.8 if has_rider else 0.0,
    )


class MultiRegionFeatureTests(unittest.TestCase):
    def test_hsv_color_signature_distinguishes_red_vs_blue(self):
        with Image.new("RGB", (64, 64), (220, 20, 20)) as red, Image.new(
            "RGB", (64, 64), (20, 40, 220)
        ) as blue:
            sig_red = compute_hsv_color_signature(red)
            sig_blue = compute_hsv_color_signature(blue)
        self.assertEqual(sig_red.shape, (COLOR_SIGNATURE_DIM,))
        self.assertAlmostEqual(float(np.linalg.norm(sig_red)), 1.0, places=5)
        self.assertLess(float(np.dot(sig_red, sig_blue)), 0.25)

    def test_store_append_load_and_crash_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = EntityFeatureStore(Path(tmp) / "features", embedding_dimension=384)
            store.initialize()

            ent1 = _entity(1, has_rider=True)
            ent2 = _entity(2, has_rider=False)
            with Image.new("RGB", (180, 160), (200, 40, 40)) as img:
                meta, full, liv, hel, suit, col = extract_entity_features_for_image(
                    img, [ent1, ent2], DeterministicFakeEmbedder()
                )
            store.append_batch(
                meta,
                full_vectors=full,
                livery_vectors=liv,
                helmet_vectors=hel,
                suit_vectors=suit,
                color_vectors=col,
            )

            # Simulate crash leaving trailing uncommitted bytes in binary & meta
            with (store.root / "full.f32").open("ab") as f:
                f.write(b"\x00" * 128)
            with store.meta_path.open("ab") as f:
                f.write(b'{"row_index":99,"incomplete":true')

            mats = store.load_all()
            self.assertEqual(len(mats.records), 2)
            self.assertEqual(mats.full.shape, (2, 384))
            self.assertTrue(mats.has_helmet[0])
            self.assertFalse(mats.has_helmet[1])
            np.testing.assert_allclose(mats.full, full, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
