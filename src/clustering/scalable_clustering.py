"""Scalable FAISS-assisted multi-signal bike identification and clustering."""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import faiss
import numpy as np

from src.config import PipelineConfig, SignalWeights
from src.embeddings.multi_region import EntityFeatureMatrices
from src.ocr.enhanced import EntityOCRResult


@dataclass(frozen=True)
class EntityAssignment:
    """Clustering and identification decision for a single BikeEntity."""

    entity_id: str
    image_id: str
    source_path: str
    cluster_id: str | None  # None -> Unsorted
    folder_name: str
    race_number: str | None
    ocr_confidence: float
    detection_confidence: float
    identification_confidence: float
    status: str  # "assigned" | "unsorted"
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "image_id": self.image_id,
            "source_path": self.source_path,
            "cluster_id": self.cluster_id,
            "folder_name": self.folder_name,
            "race_number": self.race_number,
            "ocr_confidence": self.ocr_confidence,
            "detection_confidence": self.detection_confidence,
            "identification_confidence": self.identification_confidence,
            "status": self.status,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ScalableBikeCluster:
    """One identified physical bike cluster."""

    cluster_id: str
    folder_name: str
    display_name: str
    race_number: str | None
    race_number_confidence: float
    entity_ids: tuple[str, ...]
    image_ids: tuple[str, ...]
    mean_confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "folder_name": self.folder_name,
            "display_name": self.display_name,
            "race_number": self.race_number,
            "race_number_confidence": self.race_number_confidence,
            "entity_ids": list(self.entity_ids),
            "image_ids": list(self.image_ids),
            "mean_confidence": self.mean_confidence,
        }


@dataclass(frozen=True)
class ScalableClusteringResult:
    """Complete clustering output for all detected bike entities."""

    clusters: tuple[ScalableBikeCluster, ...]
    assignments: tuple[EntityAssignment, ...]
    unsorted_entity_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_count": len(self.clusters),
            "assigned_entity_count": len(self.assignments) - len(self.unsorted_entity_ids),
            "unsorted_entity_count": len(self.unsorted_entity_ids),
            "clusters": [c.to_dict() for c in self.clusters],
            "assignments": [a.to_dict() for a in self.assignments],
        }


def _safe_norm(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        return (vec / norm).astype(np.float32, copy=False)
    return vec.astype(np.float32, copy=False)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def _faiss_topk_candidates(
    vectors: np.ndarray,
    k: int,
    *,
    batch_size: int = 1024,
) -> list[tuple[int, int]]:
    """Return candidate pairs (i, j) with i < j using batched FAISS inner-product search."""
    n, dim = vectors.shape
    if n < 2:
        return []

    k_eff = min(k + 1, n)
    vecs = np.ascontiguousarray(vectors, dtype=np.float32)

    if n <= 16000:
        index = faiss.IndexFlatIP(dim)
        index.add(vecs)
    else:
        nlist = max(16, min(256, int(np.sqrt(n))))
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(vecs)
        index.add(vecs)
        index.nprobe = min(24, nlist)

    pairs: set[tuple[int, int]] = set()
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        _, nbrs = index.search(vecs[start:end], k_eff)
        for offset, row in enumerate(nbrs):
            i = start + offset
            for j_raw in row:
                j = int(j_raw)
                if j < 0 or j == i:
                    continue
                a, b = (i, j) if i < j else (j, i)
                pairs.add((a, b))
    return sorted(pairs)


def compute_multisignal_pair_score(
    i: int,
    j: int,
    features: EntityFeatureMatrices,
    ocr_numbers: Sequence[str | None],
    ocr_confs: Sequence[float],
    weights: SignalWeights,
) -> float:
    """Compute fused multi-signal similarity in [-1, 1] between entities i and j."""
    if features.records[i].image_id == features.records[j].image_id:
        return -1.0

    num_i, conf_i = ocr_numbers[i], ocr_confs[i]
    num_j, conf_j = ocr_numbers[j], ocr_confs[j]

    # Strong conflicting race numbers prohibit merging teammates/lookalikes.
    if (
        num_i is not None
        and num_j is not None
        and num_i != num_j
        and conf_i >= weights.ocr_strong_confidence
        and conf_j >= weights.ocr_strong_confidence
    ):
        return -1.0

    active_weight = 0.0
    weighted_sum = 0.0

    sim_full = _cosine_sim(features.full[i], features.full[j])
    weighted_sum += weights.full_bike * sim_full
    active_weight += weights.full_bike

    sim_liv = _cosine_sim(features.livery[i], features.livery[j])
    weighted_sum += weights.livery * sim_liv
    active_weight += weights.livery

    if features.has_helmet[i] and features.has_helmet[j]:
        sim_hel = _cosine_sim(features.helmet[i], features.helmet[j])
        weighted_sum += weights.helmet * sim_hel
        active_weight += weights.helmet

    if features.has_suit[i] and features.has_suit[j]:
        sim_suit = _cosine_sim(features.suit[i], features.suit[j])
        weighted_sum += weights.suit * sim_suit
        active_weight += weights.suit

    sim_col = _cosine_sim(features.color[i], features.color[j])
    weighted_sum += weights.color * sim_col
    active_weight += weights.color

    visual_score = weighted_sum / max(1e-8, active_weight)

    # Apply OCR agreement boost or moderate conflict penalty.
    if num_i is not None and num_j is not None:
        min_conf = min(conf_i, conf_j)
        if num_i == num_j and min_conf >= 0.25:
            visual_score = min(1.0, visual_score + weights.ocr_match_bonus * min_conf)
        elif num_i != num_j:
            visual_score -= weights.ocr_conflict_penalty * min_conf

    return float(max(-1.0, min(1.0, visual_score)))


def _consensus_race_number(
    member_indices: Sequence[int],
    ocr_numbers: Sequence[str | None],
    ocr_confs: Sequence[float],
) -> tuple[str | None, float]:
    """Return the weighted consensus race number for a cluster, if any."""
    scores_by_num: dict[str, float] = {}
    max_conf_by_num: dict[str, float] = {}
    for idx in member_indices:
        num = ocr_numbers[idx]
        conf = ocr_confs[idx]
        if num is None or conf <= 0.0:
            continue
        scores_by_num[num] = scores_by_num.get(num, 0.0) + conf
        max_conf_by_num[num] = max(max_conf_by_num.get(num, 0.0), conf)

    if not scores_by_num:
        return None, 0.0

    best_num = max(
        scores_by_num.keys(),
        key=lambda n: (scores_by_num[n], max_conf_by_num[n], -len(n), n),
    )
    return best_num, float(max_conf_by_num[best_num])


def cluster_entities_scalable(
    features: EntityFeatureMatrices,
    *,
    ocr_results: Mapping[str, EntityOCRResult] | None = None,
    detection_scores: Mapping[str, float] | None = None,
    config: PipelineConfig | None = None,
) -> ScalableClusteringResult:
    """Cluster detected bike entities using FAISS k-NN + multi-signal fusion.

    Avoids O(n^2) memory and supports optional expected_bike_count hint,
    OCR race-number agreement/conflict, same-image exclusion, and conservative
    Unsorted routing.
    """
    if config is None:
        config = PipelineConfig()
    weights = config.weights
    records = features.records
    n = len(records)

    if n == 0:
        return ScalableClusteringResult(clusters=(), assignments=(), unsorted_entity_ids=())

    ocr_map = ocr_results or {}
    det_map = detection_scores or {}

    ocr_numbers: list[str | None] = []
    ocr_confs: list[float] = []
    det_scores: list[float] = []
    for rec in records:
        ocr = ocr_map.get(rec.entity_id)
        if ocr is not None and ocr.status == "ok" and ocr.best_number is not None:
            ocr_numbers.append(ocr.best_number)
            ocr_confs.append(float(ocr.best_confidence))
        else:
            ocr_numbers.append(None)
            ocr_confs.append(0.0)
        det_scores.append(float(det_map.get(rec.entity_id, 0.70)))

    # 1. Build sparse O(N * K) candidate pairs via FAISS on full + livery + OCR buckets.
    k = min(config.knn_neighbors, max(1, n - 1))
    candidate_pairs: set[tuple[int, int]] = set()
    if n > 1:
        candidate_pairs.update(_faiss_topk_candidates(features.full, k))
        candidate_pairs.update(_faiss_topk_candidates(features.livery, k))

    # Ensure entities sharing the same OCR number are connected as candidates
    # even across dramatically different viewing angles (front vs rear).
    by_number: dict[str, list[int]] = {}
    for idx, num in enumerate(ocr_numbers):
        if num is not None and ocr_confs[idx] >= 0.30:
            by_number.setdefault(num, []).append(idx)
    for idxs in by_number.values():
        if len(idxs) > 1:
            anchor = idxs[0]
            for other in idxs[1:]:
                a, b = (anchor, other) if anchor < other else (other, anchor)
                candidate_pairs.add((a, b))
            # Also link consecutive items in the bucket for stronger recall.
            for idx_a, idx_b in zip(idxs, idxs[1:]):
                a, b = (idx_a, idx_b) if idx_a < idx_b else (idx_b, idx_a)
                candidate_pairs.add((a, b))

    # Score candidate edges.
    scored_edges: list[tuple[float, int, int]] = []
    for i, j in candidate_pairs:
        if records[i].image_id == records[j].image_id:
            continue
        score = compute_multisignal_pair_score(
            i, j, features, ocr_numbers, ocr_confs, weights
        )
        if score >= max(0.50, config.cluster_similarity_threshold - 0.12):
            scored_edges.append((score, i, j))
    scored_edges.sort(key=lambda item: (-item[0], item[1], item[2]))

    # 2. Constrained union-merge with prototype consistency and same-image exclusion.
    parent = list(range(n))
    members: dict[int, list[int]] = {i: [i] for i in range(n)}
    cluster_images: dict[int, set[str]] = {i: {records[i].image_id} for i in range(n)}
    proto_full: dict[int, np.ndarray] = {i: features.full[i].copy() for i in range(n)}
    proto_liv: dict[int, np.ndarray] = {i: features.livery[i].copy() for i in range(n)}
    proto_col: dict[int, np.ndarray] = {i: features.color[i].copy() for i in range(n)}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def can_merge(r1: int, r2: int, min_proto_sim: float) -> tuple[bool, float]:
        if r1 == r2:
            return False, 0.0
        if not cluster_images[r1].isdisjoint(cluster_images[r2]):
            return False, -1.0

        n1, c1 = _consensus_race_number(members[r1], ocr_numbers, ocr_confs)
        n2, c2 = _consensus_race_number(members[r2], ocr_numbers, ocr_confs)
        if (
            n1 is not None
            and n2 is not None
            and n1 != n2
            and c1 >= weights.ocr_strong_confidence
            and c2 >= weights.ocr_strong_confidence
        ):
            return False, -1.0

        sim_f = _cosine_sim(proto_full[r1], proto_full[r2])
        sim_l = _cosine_sim(proto_liv[r1], proto_liv[r2])
        sim_c = _cosine_sim(proto_col[r1], proto_col[r2])
        proto_sim = 0.45 * sim_f + 0.40 * sim_l + 0.15 * sim_c

        if n1 is not None and n2 is not None and n1 == n2:
            proto_sim = min(1.0, proto_sim + weights.ocr_match_bonus * min(c1, c2))

        return proto_sim >= min_proto_sim, proto_sim

    def merge_roots(r1: int, r2: int) -> int:
        if len(members[r1]) < len(members[r2]):
            r1, r2 = r2, r1
        len1 = len(members[r1])
        len2 = len(members[r2])
        total = len1 + len2

        proto_full[r1] = _safe_norm(
            (proto_full[r1] * len1 + proto_full[r2] * len2) / total
        )
        proto_liv[r1] = _safe_norm(
            (proto_liv[r1] * len1 + proto_liv[r2] * len2) / total
        )
        proto_col[r1] = _safe_norm(
            (proto_col[r1] * len1 + proto_col[r2] * len2) / total
        )

        members[r1].extend(members[r2])
        cluster_images[r1].update(cluster_images[r2])
        del members[r2]
        del cluster_images[r2]
        del proto_full[r2]
        del proto_liv[r2]
        del proto_col[r2]
        parent[r2] = r1
        return r1

    proto_gate = max(0.45, config.cluster_similarity_threshold - 0.04)
    for edge_score, i, j in scored_edges:
        if edge_score < config.cluster_similarity_threshold:
            break
        r1, r2 = find(i), find(j)
        ok, _ = can_merge(r1, r2, proto_gate)
        if ok:
            merge_roots(r1, r2)

    # 3. Optional expected_bike_count hint refinement (never forces conflicting bikes).
    if config.expected_bike_count is not None:
        target = config.expected_bike_count
        active_roots = list(members.keys())
        if len(active_roots) > target:
            # Build FAISS index over current cluster prototypes to find safe refinements.
            relaxed_floor = max(0.60, config.cluster_similarity_threshold - 0.10)
            root_list = sorted(active_roots)
            if len(root_list) > 1:
                p_mat = np.vstack([proto_full[r] for r in root_list]).astype(np.float32)
                cand_root_pairs = _faiss_topk_candidates(p_mat, min(15, len(root_list) - 1))
                merge_cands: list[tuple[float, int, int]] = []
                for a_pos, b_pos in cand_root_pairs:
                    ra = root_list[a_pos]
                    rb = root_list[b_pos]
                    ok, psim = can_merge(ra, rb, relaxed_floor)
                    if ok:
                        merge_cands.append((psim, ra, rb))
                merge_cands.sort(key=lambda item: (-item[0], item[1], item[2]))
                for _, ra, rb in merge_cands:
                    if len(members) <= target:
                        break
                    ca, cb = find(ra), find(rb)
                    ok, _ = can_merge(ca, cb, relaxed_floor)
                    if ok:
                        merge_roots(ca, cb)

    # 4. Evaluate per-entity identification confidence & route uncertain entities to Unsorted.
    confirmed_groups: list[tuple[list[int], str | None, float]] = []
    unsorted_indices: set[int] = set()
    entity_confidences: dict[int, float] = {}
    entity_reasons: dict[int, str] = {}

    for root, idxs in sorted(members.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        cons_num, cons_conf = _consensus_race_number(idxs, ocr_numbers, ocr_confs)
        p_full = proto_full[root]
        p_liv = proto_liv[root]
        p_col = proto_col[root]

        kept_idxs: list[int] = []
        for idx in idxs:
            sim_f = _cosine_sim(features.full[idx], p_full)
            sim_l = _cosine_sim(features.livery[idx], p_liv)
            sim_c = _cosine_sim(features.color[idx], p_col)
            proto_match = 0.45 * sim_f + 0.40 * sim_l + 0.15 * sim_c

            det_s = det_scores[idx]
            ocr_s = ocr_confs[idx] if ocr_numbers[idx] == cons_num and cons_num is not None else 0.0
            support_factor = min(1.0, 0.70 + 0.10 * (len(idxs) - 1))

            if len(idxs) == 1:
                # Singleton cluster: require either strong OCR + detection OR very strong detection
                # when min_cluster_size == 1. If min_cluster_size > 1, singletons always go to Unsorted.
                id_conf = float(
                    min(
                        1.0,
                        0.45 * det_s + 0.55 * max(ocr_s, 0.35 if det_s >= 0.65 else 0.20),
                    )
                )
                if len(idxs) < config.min_cluster_size:
                    unsorted_indices.add(idx)
                    entity_confidences[idx] = id_conf
                    entity_reasons[idx] = "singleton_below_min_cluster_size"
                    continue
                if ocr_s < 0.45 and det_s < 0.65:
                    unsorted_indices.add(idx)
                    entity_confidences[idx] = id_conf
                    entity_reasons[idx] = "low_confidence_singleton"
                    continue
                kept_idxs.append(idx)
                entity_confidences[idx] = max(id_conf, config.unsorted_confidence_threshold)
                entity_reasons[idx] = "singleton_confident"
            else:
                id_conf = float(
                    min(
                        1.0,
                        (0.55 * proto_match + 0.25 * det_s + 0.20 * support_factor)
                        + (0.12 * ocr_s),
                    )
                )
                entity_confidences[idx] = id_conf
                if id_conf < config.unsorted_confidence_threshold:
                    unsorted_indices.add(idx)
                    entity_reasons[idx] = "below_unsorted_confidence_threshold"
                else:
                    kept_idxs.append(idx)
                    entity_reasons[idx] = "cluster_match"

        if len(kept_idxs) < config.min_cluster_size:
            for idx in kept_idxs:
                unsorted_indices.add(idx)
                entity_reasons[idx] = "cluster_shrunk_below_min_size"
        elif kept_idxs:
            final_num, final_ocr_conf = _consensus_race_number(
                kept_idxs, ocr_numbers, ocr_confs
            )
            confirmed_groups.append((kept_idxs, final_num, final_ocr_conf))

    # 5. Assign deterministic human-friendly cluster IDs & folder names.
    def _sort_key(group: tuple[list[int], str | None, float]) -> tuple:
        idxs, rnum, _ = group
        num_val = int(rnum) if (rnum is not None and rnum.isdigit()) else 999999
        first_id = min(records[i].entity_id for i in idxs)
        return (-len(idxs), num_val, first_id)

    confirmed_groups.sort(key=_sort_key)

    clusters: list[ScalableBikeCluster] = []
    entity_to_cluster: dict[int, ScalableBikeCluster] = {}

    for seq_num, (idxs, rnum, rconf) in enumerate(confirmed_groups, start=1):
        idxs_sorted = sorted(idxs, key=lambda i: (records[i].source_path, records[i].entity_id))
        entity_ids = tuple(records[i].entity_id for i in idxs_sorted)
        image_ids = tuple(dict.fromkeys(records[i].image_id for i in idxs_sorted))
        short_hash = hashlib.sha256("\n".join(sorted(entity_ids)).encode("utf-8")).hexdigest()[:6]
        cluster_id = f"Bike_{seq_num:03d}"
        if rnum is not None:
            folder_name = f"{cluster_id}_#{rnum}"
            display_name = f"Bike {seq_num:03d} (#{rnum})"
        else:
            folder_name = f"{cluster_id}_{short_hash}"
            display_name = f"Bike {seq_num:03d}"

        mean_conf = float(np.mean([entity_confidences[i] for i in idxs_sorted]))
        cluster_obj = ScalableBikeCluster(
            cluster_id=cluster_id,
            folder_name=folder_name,
            display_name=display_name,
            race_number=rnum,
            race_number_confidence=rconf,
            entity_ids=entity_ids,
            image_ids=image_ids,
            mean_confidence=mean_conf,
        )
        clusters.append(cluster_obj)
        for i in idxs_sorted:
            entity_to_cluster[i] = cluster_obj

    assignments: list[EntityAssignment] = []
    unsorted_ids: list[str] = []
    for idx, rec in enumerate(records):
        cluster_obj = entity_to_cluster.get(idx)
        if cluster_obj is None:
            unsorted_ids.append(rec.entity_id)
            assignments.append(
                EntityAssignment(
                    entity_id=rec.entity_id,
                    image_id=rec.image_id,
                    source_path=rec.source_path,
                    cluster_id=None,
                    folder_name="Unsorted",
                    race_number=ocr_numbers[idx],
                    ocr_confidence=ocr_confs[idx],
                    detection_confidence=det_scores[idx],
                    identification_confidence=entity_confidences.get(idx, 0.0),
                    status="unsorted",
                    reason=entity_reasons.get(idx, "unclustered"),
                )
            )
        else:
            assignments.append(
                EntityAssignment(
                    entity_id=rec.entity_id,
                    image_id=rec.image_id,
                    source_path=rec.source_path,
                    cluster_id=cluster_obj.cluster_id,
                    folder_name=cluster_obj.folder_name,
                    race_number=ocr_numbers[idx] or cluster_obj.race_number,
                    ocr_confidence=ocr_confs[idx],
                    detection_confidence=det_scores[idx],
                    identification_confidence=entity_confidences[idx],
                    status="assigned",
                    reason=entity_reasons.get(idx, "cluster_match"),
                )
            )

    return ScalableClusteringResult(
        clusters=tuple(clusters),
        assignments=tuple(assignments),
        unsorted_entity_ids=tuple(unsorted_ids),
    )
