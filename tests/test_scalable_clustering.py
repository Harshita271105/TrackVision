"""Tests for scalable FAISS multi-signal clustering."""

import time
import unittest

import numpy as np

from src.clustering.scalable_clustering import cluster_entities_scalable
from src.config import PipelineConfig
from src.embeddings.multi_region import (
    COLOR_SIGNATURE_DIM,
    EntityFeatureMatrices,
    EntityFeatureRecord,
)
from src.ocr.enhanced import EntityOCRResult


def _unit(seed: int, dim: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    v /= np.linalg.norm(v)
    return v


def _build_matrices(
    specs: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray]],
) -> EntityFeatureMatrices:
    records = []
    fulls, livs, hels, suits, cols = [], [], [], [], []
    for row_idx, (eid, img_id, vf, vl, vc) in enumerate(specs):
        records.append(
            EntityFeatureRecord(
                row_index=row_idx,
                entity_id=eid,
                image_id=img_id,
                source_path=f"{img_id}.jpg",
                model_id="test",
                has_helmet=True,
                has_suit=True,
            )
        )
        fulls.append(vf)
        livs.append(vl)
        hels.append(vf)
        suits.append(vl)
        cols.append(vc)
    n = len(records)
    return EntityFeatureMatrices(
        records=tuple(records),
        full=np.vstack(fulls).astype(np.float32),
        livery=np.vstack(livs).astype(np.float32),
        helmet=np.vstack(hels).astype(np.float32),
        suit=np.vstack(suits).astype(np.float32),
        color=np.vstack(cols).astype(np.float32),
        has_helmet=np.ones(n, dtype=bool),
        has_suit=np.ones(n, dtype=bool),
    )


class ScalableClusteringTests(unittest.TestCase):
    def test_separates_teammates_with_conflicting_race_numbers(self):
        # Identical bike livery/color vectors, but #46 vs #99!
        v_shared = _unit(10, 384)
        c_shared = _unit(11, COLOR_SIGNATURE_DIM)
        mats = _build_matrices([
            ("e1", "img1", v_shared, v_shared, c_shared),
            ("e2", "img2", v_shared, v_shared, c_shared),
            ("e3", "img3", v_shared, v_shared, c_shared),
            ("e4", "img4", v_shared, v_shared, c_shared),
        ])
        ocr = {
            "e1": EntityOCRResult("e1", "img1", "46", 0.90, (), 1),
            "e2": EntityOCRResult("e2", "img2", "46", 0.88, (), 1),
            "e3": EntityOCRResult("e3", "img3", "99", 0.92, (), 1),
            "e4": EntityOCRResult("e4", "img4", "99", 0.86, (), 1),
        }
        res = cluster_entities_scalable(mats, ocr_results=ocr)
        self.assertEqual(len(res.clusters), 2)
        nums = sorted(c.race_number for c in res.clusters)
        self.assertEqual(nums, ["46", "99"])

    def test_never_merges_two_detections_from_same_image(self):
        v = _unit(20, 384)
        c = _unit(21, COLOR_SIGNATURE_DIM)
        mats = _build_matrices([
            ("e1", "same_photo", v, v, c),
            ("e2", "same_photo", v, v, c),
        ])
        res = cluster_entities_scalable(mats, config=PipelineConfig(min_cluster_size=2))
        self.assertEqual(len(res.clusters), 0)
        self.assertEqual(len(res.unsorted_entity_ids), 2)

    def test_links_different_angles_via_confident_ocr_agreement(self):
        # Front view and rear view differ moderately visually, but both read #27 cleanly.
        v_front = _unit(30, 384)
        v_rear = _safe = (0.70 * v_front + 0.71 * _unit(31, 384))
        v_rear = (v_rear / np.linalg.norm(v_rear)).astype(np.float32)
        c = _unit(32, COLOR_SIGNATURE_DIM)
        mats = _build_matrices([
            ("e1", "img_front", v_front, v_front, c),
            ("e2", "img_rear", v_rear, v_rear, c),
        ])
        ocr = {
            "e1": EntityOCRResult("e1", "img_front", "27", 0.85, (), 1),
            "e2": EntityOCRResult("e2", "img_rear", "27", 0.82, (), 1),
        }
        res = cluster_entities_scalable(mats, ocr_results=ocr)
        self.assertEqual(len(res.clusters), 1)
        self.assertEqual(res.clusters[0].race_number, "27")
        self.assertEqual(len(res.clusters[0].entity_ids), 2)

    def test_routes_uncertain_singleton_to_unsorted(self):
        v1 = _unit(40, 384)
        v2 = _unit(41, 384)
        c1 = _unit(42, COLOR_SIGNATURE_DIM)
        c2 = _unit(43, COLOR_SIGNATURE_DIM)
        mats = _build_matrices([
            ("e1", "img1", v1, v1, c1),
            ("e2", "img2", v2, v2, c2),
        ])
        res = cluster_entities_scalable(
            mats,
            detection_scores={"e1": 0.35, "e2": 0.32},
            config=PipelineConfig(min_cluster_size=1),
        )
        self.assertEqual(len(res.clusters), 0)
        self.assertEqual(set(res.unsorted_entity_ids), {"e1", "e2"})

    def test_scales_cleanly_to_1200_entities(self):
        rng = np.random.default_rng(77)
        prototypes = [_unit(100 + b, 384) for b in range(40)]
        col_protos = [_unit(200 + b, COLOR_SIGNATURE_DIM) for b in range(40)]
        specs = []
        for idx in range(1200):
            b = idx % 40
            # In 384-D, scale=0.015 yields ||noise|| ~ 0.29 -> intra-cluster cos sim ~ 0.92
            noise = rng.normal(scale=0.015, size=384).astype(np.float32)
            v = prototypes[b] + noise
            v /= np.linalg.norm(v)
            specs.append((f"e{idx}", f"img{idx}", v, v, col_protos[b]))
        mats = _build_matrices(specs)
        t0 = time.perf_counter()
        res = cluster_entities_scalable(mats)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 5.0)
        self.assertEqual(len(res.clusters), 40)

    def test_expected_bike_count_hint_refines_split_clusters(self):
        # Two sub-clusters of the same bike at ~0.73 similarity (slightly below 0.78 threshold)
        # should merge when expected_bike_count=1 is supplied, while distinct bikes stay separate.
        v_a1 = _unit(300, 384)
        v_a2 = (0.72 * v_a1 + 0.69 * _unit(301, 384)).astype(np.float32)
        v_a2 /= np.linalg.norm(v_a2)
        c_a = _unit(302, COLOR_SIGNATURE_DIM)
        mats = _build_matrices([
            ("e1", "img1", v_a1, v_a1, c_a),
            ("e2", "img2", v_a1, v_a1, c_a),
            ("e3", "img3", v_a2, v_a2, c_a),
            ("e4", "img4", v_a2, v_a2, c_a),
        ])
        without_hint = cluster_entities_scalable(
            mats, config=PipelineConfig(cluster_similarity_threshold=0.80)
        )
        with_hint = cluster_entities_scalable(
            mats, config=PipelineConfig(cluster_similarity_threshold=0.80, expected_bike_count=1)
        )
        self.assertEqual(len(without_hint.clusters), 2)
        self.assertEqual(len(with_hint.clusters), 1)


if __name__ == "__main__":
    unittest.main()
