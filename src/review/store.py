"""Persistent review, correction, and undo/redo state for TrackVision."""

from __future__ import annotations

import copy
import json
import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.association.bike_rider import BikeEntity
from src.clustering.scalable_clustering import (
    EntityAssignment,
    ScalableBikeCluster,
    ScalableClusteringResult,
)
from src.detection.schemas import ImageDetectionRecord
from src.ocr.enhanced import EntityOCRResult

_INVALID_FOLDER_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def sanitize_folder_name(name: str, fallback: str = "Bike") -> str:
    """Return a Windows-safe single directory name."""
    cleaned = _INVALID_FOLDER_CHARS.sub("_", name.strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._ ")
    return cleaned[:96] if cleaned else fallback


@dataclass
class ClusterState:
    cluster_id: str
    folder_name: str
    display_name: str
    race_number: str | None = None
    rider_name: str | None = None
    mean_confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ClusterState":
        return cls(
            cluster_id=str(data["cluster_id"]),
            folder_name=str(data["folder_name"]),
            display_name=str(data["display_name"]),
            race_number=data.get("race_number"),
            rider_name=data.get("rider_name"),
            mean_confidence=float(data.get("mean_confidence", 0.0)),
        )


@dataclass
class EntityState:
    entity_id: str
    image_id: str
    source_path: str
    full_box: tuple[float, float, float, float]
    bike_box: tuple[float, float, float, float]
    rider_box: tuple[float, float, float, float] | None
    detection_confidence: float
    ocr_number: str | None
    ocr_confidence: float
    identification_confidence: float
    cluster_id: str | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "image_id": self.image_id,
            "source_path": self.source_path,
            "full_box": list(self.full_box),
            "bike_box": list(self.bike_box),
            "rider_box": list(self.rider_box) if self.rider_box is not None else None,
            "detection_confidence": self.detection_confidence,
            "ocr_number": self.ocr_number,
            "ocr_confidence": self.ocr_confidence,
            "identification_confidence": self.identification_confidence,
            "cluster_id": self.cluster_id,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EntityState":
        return cls(
            entity_id=str(data["entity_id"]),
            image_id=str(data["image_id"]),
            source_path=str(data["source_path"]),
            full_box=tuple(float(v) for v in data["full_box"]),  # type: ignore[arg-type]
            bike_box=tuple(float(v) for v in data["bike_box"]),  # type: ignore[arg-type]
            rider_box=(
                tuple(float(v) for v in data["rider_box"])  # type: ignore[arg-type]
                if data.get("rider_box") is not None
                else None
            ),
            detection_confidence=float(data["detection_confidence"]),
            ocr_number=data.get("ocr_number"),
            ocr_confidence=float(data.get("ocr_confidence", 0.0)),
            identification_confidence=float(data.get("identification_confidence", 0.0)),
            cluster_id=data.get("cluster_id"),
            reason=str(data.get("reason", "")),
        )


@dataclass
class ImageState:
    image_id: str
    filename: str
    relative_path: str
    processing_status: str  # "ok" | "error" | "no_bike"
    review_status: str  # "auto" | "manual"
    error: str | None = None
    is_duplicate_content: bool = False
    duplicate_of: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ImageState":
        return cls(
            image_id=str(data["image_id"]),
            filename=str(data["filename"]),
            relative_path=str(data["relative_path"]),
            processing_status=str(data["processing_status"]),
            review_status=str(data.get("review_status", "auto")),
            error=data.get("error"),
            is_duplicate_content=bool(data.get("is_duplicate_content", False)),
            duplicate_of=data.get("duplicate_of"),
        )


class ReviewSession:
    """In-memory + JSON-persisted cluster/image review and correction manager."""

    SCHEMA_VERSION = 1

    def __init__(
        self,
        *,
        state_path: str | Path,
        input_dir: str | Path,
        output_dir: str | Path,
        clusters: dict[str, ClusterState] | None = None,
        entities: dict[str, EntityState] | None = None,
        images: dict[str, ImageState] | None = None,
    ) -> None:
        self.state_path = Path(state_path)
        self.input_dir = str(Path(input_dir).resolve())
        self.output_dir = str(Path(output_dir).resolve())
        self.clusters: dict[str, ClusterState] = clusters or {}
        self.entities: dict[str, EntityState] = entities or {}
        self.images: dict[str, ImageState] = images or {}
        self._undo_stack: list[dict[str, Any]] = []
        self._redo_stack: list[dict[str, Any]] = []
        self._next_bike_seq = self._compute_next_seq()

    def _compute_next_seq(self) -> int:
        highest = 0
        for cid in self.clusters:
            m = re.match(r"^Bike_(\d+)$", cid)
            if m:
                highest = max(highest, int(m.group(1)))
        return highest + 1

    def _snapshot_data(self) -> dict[str, Any]:
        return {
            "clusters": {k: v.to_dict() for k, v in self.clusters.items()},
            "entities": {k: v.to_dict() for k, v in self.entities.items()},
            "images": {k: v.to_dict() for k, v in self.images.items()},
        }

    def _restore_snapshot(self, snap: dict[str, Any]) -> None:
        self.clusters = {
            k: ClusterState.from_dict(v) for k, v in snap["clusters"].items()
        }
        self.entities = {
            k: EntityState.from_dict(v) for k, v in snap["entities"].items()
        }
        self.images = {
            k: ImageState.from_dict(v) for k, v in snap["images"].items()
        }
        self._next_bike_seq = self._compute_next_seq()

    def _push_undo(self) -> None:
        self._undo_stack.append(copy.deepcopy(self._snapshot_data()))
        if len(self._undo_stack) > 50:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    @property
    def can_undo(self) -> bool:
        return bool(self._undo_stack)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo_stack)

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        self._redo_stack.append(copy.deepcopy(self._snapshot_data()))
        snap = self._undo_stack.pop()
        self._restore_snapshot(snap)
        self.save()
        return True

    def redo(self) -> bool:
        if not self._redo_stack:
            return False
        self._undo_stack.append(copy.deepcopy(self._snapshot_data()))
        snap = self._redo_stack.pop()
        self._restore_snapshot(snap)
        self.save()
        return True

    def save(self) -> Path:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "input_dir": self.input_dir,
            "output_dir": self.output_dir,
            **self._snapshot_data(),
        }
        tmp = self.state_path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, self.state_path)
        return self.state_path

    @classmethod
    def load(cls, state_path: str | Path) -> "ReviewSession":
        path = Path(state_path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != cls.SCHEMA_VERSION:
            raise ValueError("Unsupported review_state schema_version")
        return cls(
            state_path=path,
            input_dir=payload["input_dir"],
            output_dir=payload["output_dir"],
            clusters={
                k: ClusterState.from_dict(v)
                for k, v in payload.get("clusters", {}).items()
            },
            entities={
                k: EntityState.from_dict(v)
                for k, v in payload.get("entities", {}).items()
            },
            images={
                k: ImageState.from_dict(v)
                for k, v in payload.get("images", {}).items()
            },
        )

    @classmethod
    def build_from_pipeline(
        cls,
        *,
        state_path: str | Path,
        input_dir: str | Path,
        output_dir: str | Path,
        detection_records: Sequence[ImageDetectionRecord],
        entities: Sequence[BikeEntity],
        ocr_results: Mapping[str, EntityOCRResult],
        clustering: ScalableClusteringResult,
        duplicate_map: Mapping[str, str] | None = None,
        preserve_existing: bool = True,
    ) -> "ReviewSession":
        """Create or update a ReviewSession from pipeline results.

        If ``preserve_existing=True`` and ``state_path`` exists, manual edits
        (custom cluster names/renames and manual entity assignments) are
        preserved for matching entity IDs.
        """
        existing: ReviewSession | None = None
        if preserve_existing and Path(state_path).exists():
            try:
                existing = cls.load(state_path)
            except Exception:
                existing = None

        clusters: dict[str, ClusterState] = {}
        for c in clustering.clusters:
            clusters[c.cluster_id] = ClusterState(
                cluster_id=c.cluster_id,
                folder_name=c.folder_name,
                display_name=c.display_name,
                race_number=c.race_number,
                rider_name=None,
                mean_confidence=c.mean_confidence,
            )

        assignment_by_entity = {a.entity_id: a for a in clustering.assignments}
        entities_by_image: dict[str, list[str]] = {}
        entity_states: dict[str, EntityState] = {}

        for ent in entities:
            entities_by_image.setdefault(ent.image_id, []).append(ent.entity_id)
            assign = assignment_by_entity.get(ent.entity_id)
            ocr = ocr_results.get(ent.entity_id)
            ocr_num = ocr.best_number if (ocr and ocr.status == "ok") else None
            ocr_conf = ocr.best_confidence if (ocr and ocr.status == "ok") else 0.0

            cluster_id = assign.cluster_id if assign is not None else None
            id_conf = assign.identification_confidence if assign is not None else 0.0
            reason = assign.reason if assign is not None else "unassigned"

            entity_states[ent.entity_id] = EntityState(
                entity_id=ent.entity_id,
                image_id=ent.image_id,
                source_path=ent.source_path,
                full_box=ent.full_box,
                bike_box=ent.bike_box,
                rider_box=ent.rider_box,
                detection_confidence=ent.bike_score,
                ocr_number=ocr_num,
                ocr_confidence=ocr_conf,
                identification_confidence=id_conf,
                cluster_id=cluster_id,
                reason=reason,
            )

        dup_map = duplicate_map or {}
        image_states: dict[str, ImageState] = {}
        for rec in detection_records:
            has_entities = bool(entities_by_image.get(rec.image_id))
            if rec.status != "ok":
                proc_status = "error"
            elif not has_entities:
                proc_status = "no_bike"
            else:
                proc_status = "ok"

            image_states[rec.image_id] = ImageState(
                image_id=rec.image_id,
                filename=Path(rec.source_path).name,
                relative_path=rec.source_path,
                processing_status=proc_status,
                review_status="auto",
                error=rec.error,
                is_duplicate_content=rec.image_id in dup_map,
                duplicate_of=dup_map.get(rec.image_id),
            )

        # Preserve prior manual edits if resuming/re-running.
        if existing is not None:
            for cid, old_c in existing.clusters.items():
                if cid in clusters and (old_c.rider_name or old_c.display_name != clusters[cid].display_name):
                    clusters[cid].folder_name = old_c.folder_name
                    clusters[cid].display_name = old_c.display_name
                    clusters[cid].rider_name = old_c.rider_name
                    clusters[cid].race_number = old_c.race_number
            for img_id, old_img in existing.images.items():
                if old_img.review_status == "manual" and img_id in image_states:
                    image_states[img_id].review_status = "manual"
                    for eid in entities_by_image.get(img_id, []):
                        old_ent = existing.entities.get(eid)
                        if old_ent is not None and eid in entity_states:
                            if old_ent.cluster_id is not None and old_ent.cluster_id not in clusters:
                                if old_ent.cluster_id in existing.clusters:
                                    clusters[old_ent.cluster_id] = copy.deepcopy(
                                        existing.clusters[old_ent.cluster_id]
                                    )
                            entity_states[eid].cluster_id = old_ent.cluster_id
                            entity_states[eid].reason = "manual_preserved"

        session = cls(
            state_path=state_path,
            input_dir=input_dir,
            output_dir=output_dir,
            clusters=clusters,
            entities=entity_states,
            images=image_states,
        )
        session._prune_empty_clusters()
        session.save()
        return session

    def _prune_empty_clusters(self) -> None:
        used = {e.cluster_id for e in self.entities.values() if e.cluster_id is not None}
        for cid in list(self.clusters.keys()):
            if cid not in used:
                del self.clusters[cid]

    def _unique_folder_name(self, desired: str, exclude_cluster_id: str | None = None) -> str:
        base = sanitize_folder_name(desired, "Bike")
        existing = {
            c.folder_name.lower()
            for cid, c in self.clusters.items()
            if cid != exclude_cluster_id
        }
        if base.lower() not in existing and base.lower() not in {
            "unsorted", "multiple_bikes", "reports", "contact_sheets"
        }:
            return base
        idx = 2
        while True:
            cand = f"{base}_{idx}"
            if cand.lower() not in existing:
                return cand
            idx += 1

    def _refresh_cluster_stats(self, cluster_id: str) -> None:
        if cluster_id not in self.clusters:
            return
        members = [e for e in self.entities.values() if e.cluster_id == cluster_id]
        if members:
            self.clusters[cluster_id].mean_confidence = sum(
                m.identification_confidence for m in members
            ) / len(members)

    def entities_for_cluster(self, cluster_id: str | None) -> list[EntityState]:
        return sorted(
            (e for e in self.entities.values() if e.cluster_id == cluster_id),
            key=lambda e: (e.source_path, e.entity_id),
        )

    def entities_for_image(self, image_id: str) -> list[EntityState]:
        return sorted(
            (e for e in self.entities.values() if e.image_id == image_id),
            key=lambda e: e.entity_id,
        )

    def image_routing(self, image_id: str) -> tuple[str, tuple[str, ...]]:
        """Return (destination_folder_name, assigned_cluster_ids) for one image."""
        img = self.images[image_id]
        ents = self.entities_for_image(image_id)
        assigned_cids = tuple(
            dict.fromkeys(
                e.cluster_id for e in ents if e.cluster_id is not None and e.cluster_id in self.clusters
            )
        )
        if img.processing_status == "error" or not assigned_cids:
            return "Unsorted", ()
        if len(assigned_cids) >= 2:
            return "Multiple_Bikes", assigned_cids
        cid = assigned_cids[0]
        return self.clusters[cid].folder_name, assigned_cids

    def merge_clusters(
        self,
        source_cluster_ids: Sequence[str],
        target_cluster_id: str,
    ) -> None:
        """Merge one or more source clusters into ``target_cluster_id``."""
        if target_cluster_id not in self.clusters:
            raise KeyError(f"Unknown target cluster: {target_cluster_id}")
        sources = [cid for cid in source_cluster_ids if cid != target_cluster_id]
        if not sources:
            return
        for cid in sources:
            if cid not in self.clusters:
                raise KeyError(f"Unknown source cluster: {cid}")

        self._push_undo()
        source_set = set(sources)
        for ent in self.entities.values():
            if ent.cluster_id in source_set:
                ent.cluster_id = target_cluster_id
                ent.reason = "manual_merge"
                if ent.image_id in self.images:
                    self.images[ent.image_id].review_status = "manual"
        for cid in sources:
            del self.clusters[cid]
        self._refresh_cluster_stats(target_cluster_id)
        self.save()

    def split_cluster(
        self,
        cluster_id: str,
        entity_ids_to_split: Sequence[str],
        *,
        display_name: str | None = None,
        race_number: str | None = None,
    ) -> str:
        """Split selected entities from ``cluster_id`` into a brand-new cluster."""
        if cluster_id not in self.clusters:
            raise KeyError(f"Unknown cluster: {cluster_id}")
        target_ids = set(entity_ids_to_split)
        if not target_ids:
            raise ValueError("Select at least one item to split")

        current_members = self.entities_for_cluster(cluster_id)
        moving = [e for e in current_members if e.entity_id in target_ids]
        if not moving:
            raise ValueError("No matching entities found in source cluster")
        if len(moving) == len(current_members):
            raise ValueError("Cannot split every item out of a cluster; leave at least one")

        self._push_undo()
        new_cid = f"Bike_{self._next_bike_seq:03d}"
        self._next_bike_seq += 1

        inferred_num = race_number
        if inferred_num is None:
            nums = [e.ocr_number for e in moving if e.ocr_number]
            if nums:
                inferred_num = max(set(nums), key=nums.count)

        if display_name and display_name.strip():
            disp = display_name.strip()
            raw_folder = f"{new_cid}_{disp}"
        elif inferred_num:
            disp = f"Bike {self._next_bike_seq - 1:03d} (#{inferred_num})"
            raw_folder = f"{new_cid}_#{inferred_num}"
        else:
            disp = f"Bike {self._next_bike_seq - 1:03d}"
            raw_folder = new_cid

        folder = self._unique_folder_name(raw_folder)
        self.clusters[new_cid] = ClusterState(
            cluster_id=new_cid,
            folder_name=folder,
            display_name=disp,
            race_number=inferred_num,
            mean_confidence=sum(e.identification_confidence for e in moving) / len(moving),
        )
        for ent in moving:
            ent.cluster_id = new_cid
            ent.reason = "manual_split"
            if ent.image_id in self.images:
                self.images[ent.image_id].review_status = "manual"

        self._refresh_cluster_stats(cluster_id)
        self.save()
        return new_cid

    def move_entities(
        self,
        entity_ids: Sequence[str],
        target_cluster_id: str | None,
    ) -> None:
        """Move entities to ``target_cluster_id`` (or None for Unsorted)."""
        if target_cluster_id is not None and target_cluster_id not in self.clusters:
            raise KeyError(f"Unknown target cluster: {target_cluster_id}")
        target_set = set(entity_ids)
        if not target_set:
            return

        self._push_undo()
        touched_clusters: set[str] = set()
        for eid in target_set:
            ent = self.entities.get(eid)
            if ent is None:
                continue
            if ent.cluster_id is not None:
                touched_clusters.add(ent.cluster_id)
            ent.cluster_id = target_cluster_id
            ent.reason = "manual_unsorted" if target_cluster_id is None else "manual_move"
            if ent.image_id in self.images:
                self.images[ent.image_id].review_status = "manual"

        self._prune_empty_clusters()
        if target_cluster_id is not None:
            touched_clusters.add(target_cluster_id)
        for cid in touched_clusters:
            self._refresh_cluster_stats(cid)
        self.save()

    def move_images(
        self,
        image_ids: Sequence[str],
        target_cluster_id: str | None,
    ) -> None:
        """Move all entities of the given images to ``target_cluster_id`` or Unsorted.

        If an image previously had no detected entities (e.g. ``no_bike``) and
        the user manually assigns it to a cluster, creates a manual EntityState
        so the assignment persists and exports cleanly.
        """
        if target_cluster_id is not None and target_cluster_id not in self.clusters:
            raise KeyError(f"Unknown target cluster: {target_cluster_id}")
        if not image_ids:
            return

        self._push_undo()
        touched_clusters: set[str] = set()
        for img_id in image_ids:
            img = self.images.get(img_id)
            if img is None:
                continue
            img.review_status = "manual"
            img_entities = self.entities_for_image(img_id)
            if not img_entities and target_cluster_id is not None:
                manual_eid = f"manual-{img_id[:24]}"
                self.entities[manual_eid] = EntityState(
                    entity_id=manual_eid,
                    image_id=img_id,
                    source_path=img.relative_path,
                    full_box=(0.0, 0.0, 1.0, 1.0),
                    bike_box=(0.0, 0.0, 1.0, 1.0),
                    rider_box=None,
                    detection_confidence=0.0,
                    ocr_number=None,
                    ocr_confidence=0.0,
                    identification_confidence=1.0,
                    cluster_id=target_cluster_id,
                    reason="manual_image_assign",
                )
            else:
                for ent in img_entities:
                    if ent.cluster_id is not None:
                        touched_clusters.add(ent.cluster_id)
                    ent.cluster_id = target_cluster_id
                    ent.reason = (
                        "manual_unsorted" if target_cluster_id is None else "manual_move"
                    )

        self._prune_empty_clusters()
        if target_cluster_id is not None:
            touched_clusters.add(target_cluster_id)
        for cid in touched_clusters:
            self._refresh_cluster_stats(cid)
        self.save()

    def create_cluster_for_images(
        self,
        image_ids: Sequence[str],
        *,
        display_name: str | None = None,
        race_number: str | None = None,
    ) -> str:
        """Create a brand-new bike cluster and assign the given images to it."""
        if not image_ids:
            raise ValueError("image_ids must not be empty")
        self._push_undo()
        new_cid = f"Bike_{self._next_bike_seq:03d}"
        self._next_bike_seq += 1

        disp = (display_name or "").strip() or (
            f"Bike {self._next_bike_seq - 1:03d} (#{race_number})"
            if race_number
            else f"Bike {self._next_bike_seq - 1:03d}"
        )
        raw_folder = f"{new_cid}_{disp}" if display_name else (
            f"{new_cid}_#{race_number}" if race_number else new_cid
        )
        folder = self._unique_folder_name(raw_folder)
        self.clusters[new_cid] = ClusterState(
            cluster_id=new_cid,
            folder_name=folder,
            display_name=disp,
            race_number=race_number,
            mean_confidence=1.0,
        )
        # Clear undo pushed by nested call by directly reassigning:
        for img_id in image_ids:
            img = self.images.get(img_id)
            if img is None:
                continue
            img.review_status = "manual"
            img_ents = self.entities_for_image(img_id)
            if not img_ents:
                manual_eid = f"manual-{img_id[:24]}"
                self.entities[manual_eid] = EntityState(
                    entity_id=manual_eid,
                    image_id=img_id,
                    source_path=img.relative_path,
                    full_box=(0.0, 0.0, 1.0, 1.0),
                    bike_box=(0.0, 0.0, 1.0, 1.0),
                    rider_box=None,
                    detection_confidence=0.0,
                    ocr_number=race_number,
                    ocr_confidence=0.0,
                    identification_confidence=1.0,
                    cluster_id=new_cid,
                    reason="manual_new_cluster",
                )
            else:
                for ent in img_ents:
                    ent.cluster_id = new_cid
                    ent.reason = "manual_new_cluster"
        self._prune_empty_clusters()
        self._refresh_cluster_stats(new_cid)
        self.save()
        return new_cid

    def rename_cluster(
        self,
        cluster_id: str,
        *,
        rider_name: str | None = None,
        display_name: str | None = None,
        race_number: str | None = None,
    ) -> ClusterState:
        """Rename a bike cluster (e.g., to rider name) and update its folder name."""
        if cluster_id not in self.clusters:
            raise KeyError(f"Unknown cluster: {cluster_id}")

        self._push_undo()
        cluster = self.clusters[cluster_id]

        if race_number is not None:
            cleaned_num = race_number.strip().lstrip("#")
            cluster.race_number = cleaned_num if cleaned_num else None

        if rider_name is not None:
            cleaned_rider = rider_name.strip()
            cluster.rider_name = cleaned_rider if cleaned_rider else None

        if display_name is not None and display_name.strip():
            cluster.display_name = display_name.strip()
        else:
            parts = [cluster.cluster_id.replace("_", " ")]
            if cluster.race_number:
                parts.append(f"#{cluster.race_number}")
            if cluster.rider_name:
                parts.append(cluster.rider_name)
            cluster.display_name = " - ".join(parts)

        folder_parts = [cluster.cluster_id]
        if cluster.race_number:
            folder_parts.append(f"#{cluster.race_number}")
        if cluster.rider_name:
            folder_parts.append(cluster.rider_name)
        elif display_name and not cluster.rider_name:
            folder_parts.append(display_name.strip())

        cluster.folder_name = self._unique_folder_name(
            "_".join(folder_parts),
            exclude_cluster_id=cluster_id,
        )

        for ent in self.entities.values():
            if ent.cluster_id == cluster_id and ent.image_id in self.images:
                self.images[ent.image_id].review_status = "manual"

        self.save()
        return cluster
