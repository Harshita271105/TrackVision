"""End-to-end resumable pipeline runner for TrackVision."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from PIL import Image

from src.association.bike_rider import (
    AssociationConfig,
    BikeEntity,
    associate_bikes_and_riders,
)
from src.clustering.scalable_clustering import (
    ScalableClusteringResult,
    cluster_entities_scalable,
)
from src.config import (
    ModelPaths,
    PipelineConfig,
    enforce_offline_env,
    resolve_device,
)
from src.detection.adapter import RTDetrDetector
from src.detection.batch_runner import run_batch
from src.detection.cropper import CropConfig, crop_detections
from src.detection.image_ids import image_id_from_relative_path
from src.detection.manifest import DetectionManifest, ManifestConfig, read_manifest
from src.detection.schemas import ImageDetectionRecord
from src.embeddings.adapter import DEFAULT_EMBEDDING_DIMENSION, DinoV2Embedder
from src.embeddings.batch_runner import run_embedding_batch
from src.embeddings.multi_region import (
    EntityFeatureStore,
    extract_entity_features_for_image,
)
from src.embeddings.storage import EmbeddingStore
from src.export.organizer import ExportSummary, export_outputs
from src.image_loader import ImageLoader, load_oriented_image
from src.ocr.adapter import EasyOCRAdapter
from src.ocr.batch_runner import run_ocr_batch
from src.ocr.enhanced import EnhancedRaceNumberRecognizer, EntityOCRResult
from src.ocr.manifest import OCRManifestConfig
from src.review.store import ReviewSession


class JobCancelledError(InterruptedError):
    """Raised when a user cancels an active TrackVision job."""


@dataclass(frozen=True)
class JobProgress:
    """Real-time progress snapshot emitted to CLI or GUI observers."""

    stage: str
    stage_index: int
    total_stages: int
    completed: int
    total: int
    message: str
    elapsed_seconds: float
    items_per_second: float
    eta_seconds: float | None
    warnings: int = 0
    errors: int = 0


ProgressCallback = Callable[[JobProgress], None]


def _serialize(value: Any) -> Any:
    """Convert summaries and nested values into JSON-compatible data."""
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _serialize(value.to_dict())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (tuple, list)):
        return [_serialize(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _serialize(item) for key, item in value.items()}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _save_state(state_path: Path, state: dict) -> None:
    """Write job state atomically to reduce corruption risk."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = state_path.with_suffix(".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(state, file, indent=2, ensure_ascii=False)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary_path, state_path)


def _file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_jsonl_dict(path: Path, key_field: str) -> dict[str, dict[str, Any]]:
    """Read a crash-tolerant append-only JSONL file, truncating an incomplete tail."""
    if not path.exists():
        return {}
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        last_nl = raw.rfind(b"\n")
        valid_end = last_nl + 1 if last_nl >= 0 else 0
        with path.open("r+b") as handle:
            handle.truncate(valid_end)
            handle.flush()
            os.fsync(handle.fileno())
        raw = raw[:valid_end]

    entries: dict[str, dict[str, Any]] = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        entries[str(item[key_field])] = item
    return entries


def _append_jsonl_lines(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(
                json.dumps(dict(row), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                + "\n"
            )
        handle.flush()
        os.fsync(handle.fileno())


def _relative_source_path(path: str | Path, root: Path) -> str:
    return Path(path).resolve().relative_to(root.resolve()).as_posix()


def run_pipeline(
    *,
    input_dir: str | Path,
    output_dir: str | Path,
    detector: Any,
    recognizer: Any,
    embedder: Any,
    ocr_config: Any,
    recursive: bool = True,
    suppression_enabled: bool = False,
) -> dict:
    """Backward-compatible stage 1-3 pipeline runner (preserved for existing tests)."""
    input_root = Path(input_dir).resolve()
    job_root = Path(output_dir).resolve()

    if not input_root.exists() or not input_root.is_dir():
        raise NotADirectoryError(
            f"Input directory does not exist: {input_root}"
        )

    job_root.mkdir(parents=True, exist_ok=True)

    crops_dir = job_root / "crops"
    embeddings_dir = job_root / "embeddings"

    detection_manifest = job_root / "detections.jsonl"
    ocr_manifest = job_root / "ocr.jsonl"
    state_path = job_root / "job_state.json"

    state = {
        "pipeline": "trackvision_pipeline_v1",
        "input_dir": str(input_root),
        "output_dir": str(job_root),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "stages": {},
    }

    if state_path.exists():
        try:
            with state_path.open("r", encoding="utf-8") as file:
                previous_state = json.load(file)
            if (
                previous_state.get("input_dir") == str(input_root)
                and previous_state.get("pipeline") == "trackvision_pipeline_v1"
            ):
                state = previous_state
                state["status"] = "running"
        except (json.JSONDecodeError, OSError):
            pass

    def update_stage(name: str, status: str, summary: Any = None) -> None:
        state["stages"][name] = {
            "status": status,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        if summary is not None:
            state["stages"][name]["summary"] = _serialize(summary)
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        _save_state(state_path, state)

    try:
        update_stage("detection", "running")
        detection_summary = run_batch(
            input_dir=input_root,
            manifest_path=detection_manifest,
            crop_output_dir=crops_dir,
            detector=detector,
            recursive=recursive,
            suppression_enabled=suppression_enabled,
        )
        update_stage("detection", "completed", detection_summary)

        update_stage("ocr", "running")
        ocr_summary = run_ocr_batch(
            crop_root=crops_dir,
            detection_manifest_path=detection_manifest,
            ocr_manifest_path=ocr_manifest,
            recognizer=recognizer,
            config=ocr_config,
        )
        update_stage("ocr", "completed", ocr_summary)

        update_stage("embeddings", "running")
        embedding_store = EmbeddingStore(
            root=embeddings_dir,
            embedding_dimension=384,
        )
        embedding_store.initialize()

        embedding_summary = run_embedding_batch(
            crop_dir=crops_dir,
            store=embedding_store,
            embedder=embedder,
            recursive=True,
        )
        update_stage("embeddings", "completed", embedding_summary)

        state["status"] = "completed"
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        _save_state(state_path, state)

        return {
            "status": "completed",
            "job_dir": str(job_root),
            "detection": _serialize(detection_summary),
            "ocr": _serialize(ocr_summary),
            "embeddings": _serialize(embedding_summary),
        }

    except Exception as exc:
        state["status"] = "failed"
        state["error"] = f"{type(exc).__name__}: {exc}"
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        _save_state(state_path, state)
        raise


def load_offline_models(
    *,
    config: PipelineConfig,
    model_paths: ModelPaths | None = None,
) -> tuple[RTDetrDetector, EasyOCRAdapter | None, DinoV2Embedder]:
    """Load all local models strictly offline using the resolved compute device."""
    enforce_offline_env()
    paths = model_paths or ModelPaths.discover()
    device = resolve_device(config.device)

    detector = RTDetrDetector.from_pretrained(
        paths.detector_model_id,
        confidence_threshold=config.detection_confidence,
        local_files_only=True,
        device=device,
    )
    embedder = DinoV2Embedder.from_pretrained(
        paths.embedder_model_id,
        local_files_only=True,
        device=device,
    )
    ocr_adapter: EasyOCRAdapter | None = None
    if config.ocr_enabled:
        ocr_adapter = EasyOCRAdapter.from_local_weights(
            paths.ocr_models_dir,
            gpu=(device == "cuda"),
        )
    return detector, ocr_adapter, embedder


def run_full_job(
    *,
    input_dir: str | Path,
    output_dir: str | Path,
    config: PipelineConfig | None = None,
    detector: Any = None,
    ocr_adapter: Any = None,
    embedder: Any = None,
    model_paths: ModelPaths | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    save_detection_crops: bool = False,
) -> dict[str, Any]:
    """Execute the complete offline TrackVision workflow with resume & persistence.

    Stages:
      1. Ingestion & Detection (batched, resumable)
      2. Rider-to-Bike Association (spatial pairing & paddock/crowd filtering)
      3. Enhanced Race-Number OCR + Multi-Region Embeddings (single-pass decode)
      4. Scalable Multi-Signal Clustering (FAISS k-NN + OCR fusion)
      5. Review State Persistence (preserving manual corrections if resuming)
      6. Output Folder Organization, CSV/JSON Reports & Contact Sheets
    """
    enforce_offline_env()
    cfg = config or PipelineConfig()
    input_root = Path(input_dir).resolve()
    job_root = Path(output_dir).resolve()

    if not input_root.exists() or not input_root.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {input_root}")
    job_root.mkdir(parents=True, exist_ok=True)

    total_stages = 6
    job_t0 = time.perf_counter()

    def check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Job cancelled by user")

    def emit(
        stage: str,
        stage_index: int,
        completed: int,
        total: int,
        message: str,
        stage_t0: float,
        *,
        warnings: int = 0,
        errors: int = 0,
    ) -> None:
        if progress_callback is None:
            return
        elapsed = max(1e-6, time.perf_counter() - stage_t0)
        rate = completed / elapsed if completed > 0 else 0.0
        eta = ((total - completed) / rate) if (rate > 0 and total > completed) else None
        progress_callback(
            JobProgress(
                stage=stage,
                stage_index=stage_index,
                total_stages=total_stages,
                completed=completed,
                total=total,
                message=message,
                elapsed_seconds=time.perf_counter() - job_t0,
                items_per_second=rate,
                eta_seconds=eta,
                warnings=warnings,
                errors=errors,
            )
        )

    if detector is None or embedder is None or (cfg.ocr_enabled and ocr_adapter is None):
        emit("Loading Models", 1, 0, 1, "Loading offline AI models...", time.perf_counter())
        auto_det, auto_ocr, auto_emb = load_offline_models(
            config=cfg, model_paths=model_paths
        )
        if detector is None:
            detector = auto_det
        if embedder is None:
            embedder = auto_emb
        if cfg.ocr_enabled and ocr_adapter is None:
            ocr_adapter = auto_ocr

    state_path = job_root / "job_state.json"
    detection_manifest_path = job_root / "detections.jsonl"
    entities_path = job_root / "entities.jsonl"
    entity_ocr_path = job_root / "entity_ocr.jsonl"
    features_dir = job_root / "entity_features"
    review_state_path = job_root / "review_state.json"
    crops_dir = job_root / "crops"
    duplicates_path = job_root / "duplicates.json"

    state: dict[str, Any] = {
        "pipeline": "trackvision_full_v2",
        "input_dir": str(input_root),
        "output_dir": str(job_root),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "config": cfg.to_dict(),
        "status": "running",
        "stages": {},
    }
    if state_path.exists():
        try:
            prev = json.loads(state_path.read_text(encoding="utf-8"))
            if prev.get("input_dir") == str(input_root) and prev.get("pipeline") == "trackvision_full_v2":
                state = prev
                state["status"] = "running"
                state["config"] = cfg.to_dict()
        except Exception:
            pass

    def update_stage(name: str, status: str, summary: Any = None) -> None:
        state["stages"][name] = {
            "status": status,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        if summary is not None:
            state["stages"][name]["summary"] = _serialize(summary)
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        _save_state(state_path, state)

    try:
        # ------------------------------------------------------------------ #
        # Stage 1: Scan & Batched Object Detection (Resumable)
        # ------------------------------------------------------------------ #
        stage_t0 = time.perf_counter()
        update_stage("detection", "running")
        emit("Scanning & Detection", 1, 0, 1, "Scanning input folder...", stage_t0)

        loader = ImageLoader(
            input_root,
            recursive=cfg.recursive,
            deep_validate=cfg.deep_validate,
        )
        discovered_records = list(loader)
        loader_failures = loader.failures
        total_valid = len(discovered_records)

        model_id = str(getattr(detector, "model_id", "unknown"))
        threshold = float(getattr(detector, "confidence_threshold", cfg.detection_confidence))
        det_manifest_cfg = ManifestConfig(
            model_id=model_id,
            confidence_threshold=threshold,
            settings={"pipeline": "trackvision_full_v2"},
        )
        det_manifest = DetectionManifest(detection_manifest_path, det_manifest_cfg)

        duplicate_map: dict[str, str] = {}
        seen_hashes: dict[str, str] = {}
        if duplicates_path.exists():
            try:
                loaded_dup = json.loads(duplicates_path.read_text(encoding="utf-8"))
                duplicate_map = dict(loaded_dup.get("duplicate_map", {}))
                seen_hashes = dict(loaded_dup.get("seen_hashes", {}))
            except Exception:
                pass

        pending_meta = []
        skipped_det = 0
        for meta in discovered_records:
            rel = _relative_source_path(meta.path, input_root)
            img_id = image_id_from_relative_path(rel)
            if not det_manifest.should_process(img_id):
                skipped_det += 1
            else:
                pending_meta.append((meta, rel, img_id))

        processed_det = 0
        failed_det = 0
        has_batch_detect = callable(getattr(detector, "detect_batch", None))
        batch_sz = max(1, cfg.detection_batch_size) if has_batch_detect else 1

        for batch_start in range(0, len(pending_meta), batch_sz):
            check_cancel()
            batch_items = pending_meta[batch_start : batch_start + batch_sz]
            opened_images: list[tuple[Any, str, str, Image.Image]] = []

            for meta, rel, img_id in batch_items:
                try:
                    file_hash = _file_sha256(Path(meta.path))
                    if file_hash in seen_hashes and seen_hashes[file_hash] != img_id:
                        duplicate_map[img_id] = seen_hashes[file_hash]
                    else:
                        seen_hashes.setdefault(file_hash, img_id)
                    img = load_oriented_image(meta.path)
                    opened_images.append((meta, rel, img_id, img))
                except Exception as exc:
                    det_manifest.append(
                        ImageDetectionRecord(
                            image_id=img_id,
                            source_path=rel,
                            model_id=model_id,
                            confidence_threshold=threshold,
                            detections=(),
                            status="error",
                            error=f"{type(exc).__name__}: {exc}",
                        )
                    )
                    failed_det += 1

            if opened_images:
                try:
                    if has_batch_detect and len(opened_images) > 1:
                        batch_results = detector.detect_batch(
                            [item[3] for item in opened_images]
                        )
                    else:
                        batch_results = tuple(
                            detector.detect(item[3]) for item in opened_images
                        )

                    for (meta, rel, img_id, img), dets in zip(opened_images, batch_results):
                        rec = ImageDetectionRecord(
                            image_id=img_id,
                            source_path=rel,
                            model_id=model_id,
                            confidence_threshold=threshold,
                            detections=tuple(dets),
                            image_width=img.width,
                            image_height=img.height,
                            exif_orientation=meta.exif_orientation,
                            status="ok",
                            error=None,
                        )
                        if save_detection_crops:
                            crop_detections(img, rec, crops_dir, config=CropConfig())
                        det_manifest.append(rec)
                        processed_det += 1
                except Exception:
                    for meta, rel, img_id, img in opened_images:
                        try:
                            dets = tuple(detector.detect(img))
                            rec = ImageDetectionRecord(
                                image_id=img_id,
                                source_path=rel,
                                model_id=model_id,
                                confidence_threshold=threshold,
                                detections=dets,
                                image_width=img.width,
                                image_height=img.height,
                                exif_orientation=meta.exif_orientation,
                                status="ok",
                                error=None,
                            )
                            det_manifest.append(rec)
                            processed_det += 1
                        except Exception as item_exc:
                            det_manifest.append(
                                ImageDetectionRecord(
                                    image_id=img_id,
                                    source_path=rel,
                                    model_id=model_id,
                                    confidence_threshold=threshold,
                                    detections=(),
                                    status="error",
                                    error=f"{type(item_exc).__name__}: {item_exc}",
                                )
                            )
                            failed_det += 1
                finally:
                    for _, _, _, img in opened_images:
                        img.close()

            done_so_far = skipped_det + processed_det + failed_det
            emit(
                "Detection",
                1,
                done_so_far,
                max(1, total_valid),
                f"Detected {done_so_far}/{total_valid} images",
                stage_t0,
                warnings=loader.summary.skipped_unsupported + len(duplicate_map),
                errors=failed_det + len(loader_failures),
            )
            if (batch_start // batch_sz) % 50 == 49:
                gc.collect()

        for failure in loader_failures:
            rel = _relative_source_path(failure.path, input_root)
            img_id = image_id_from_relative_path(rel)
            if det_manifest.should_process(img_id):
                det_manifest.append(
                    ImageDetectionRecord(
                        image_id=img_id,
                        source_path=rel,
                        model_id=model_id,
                        confidence_threshold=threshold,
                        detections=(),
                        status="error",
                        error=f"{failure.error_type}: {failure.message}",
                    )
                )
                failed_det += 1

        duplicates_path.write_text(
            json.dumps(
                {"duplicate_map": duplicate_map, "seen_hashes": seen_hashes},
                indent=2,
            ),
            encoding="utf-8",
        )

        det_summary = {
            "discovered_valid": total_valid,
            "processed": processed_det,
            "skipped_resumed": skipped_det,
            "failed": failed_det,
            "unsupported_files": loader.summary.skipped_unsupported,
            "duplicate_content_files": len(duplicate_map),
        }
        update_stage("detection", "completed", det_summary)

        # ------------------------------------------------------------------ #
        # Stage 2: Rider-to-Bike Association (Resumable)
        # ------------------------------------------------------------------ #
        check_cancel()
        stage_t0 = time.perf_counter()
        update_stage("association", "running")

        all_det_records = list(det_manifest.latest_records.values())
        assoc_cfg = AssociationConfig(
            bike_suppression_iou=cfg.suppression_iou_threshold,
            bike_suppression_ios=cfg.suppression_ios_threshold,
            min_bike_score=min(0.25, cfg.detection_confidence),
        )

        existing_assoc = _load_jsonl_dict(entities_path, "image_id")
        new_assoc_rows: list[dict[str, Any]] = []
        all_entities: list[BikeEntity] = []

        for idx, rec in enumerate(all_det_records, start=1):
            if rec.image_id in existing_assoc:
                row = existing_assoc[rec.image_id]
                for ed in row.get("entities", []):
                    all_entities.append(BikeEntity.from_dict(ed))
            else:
                ents = associate_bikes_and_riders(rec, config=assoc_cfg)
                all_entities.extend(ents)
                new_assoc_rows.append(
                    {
                        "image_id": rec.image_id,
                        "entities": [e.to_dict() for e in ents],
                    }
                )
            if idx % 200 == 0 or idx == len(all_det_records):
                emit(
                    "Rider-Bike Association",
                    2,
                    idx,
                    max(1, len(all_det_records)),
                    f"Associated {len(all_entities)} bike entities",
                    stage_t0,
                )

        _append_jsonl_lines(entities_path, new_assoc_rows)
        update_stage(
            "association",
            "completed",
            {"images": len(all_det_records), "entities_found": len(all_entities)},
        )

        # ------------------------------------------------------------------ #
        # Stage 3 & 4: Race-Number OCR + Multi-Region Embeddings (Single-Decode)
        # ------------------------------------------------------------------ #
        check_cancel()
        stage_t0 = time.perf_counter()
        update_stage("ocr", "running")
        update_stage("embeddings", "running")

        existing_ocr_raw = _load_jsonl_dict(entity_ocr_path, "entity_id")
        ocr_results: dict[str, EntityOCRResult] = {
            eid: EntityOCRResult.from_dict(data)
            for eid, data in existing_ocr_raw.items()
            if data.get("status") == "ok"
        }

        feature_store = EntityFeatureStore(
            features_dir,
            embedding_dimension=DEFAULT_EMBEDDING_DIMENSION,
        )
        committed_feature_ids = feature_store.committed_entity_ids()

        recognizer = (
            EnhancedRaceNumberRecognizer(
                ocr_adapter,
                min_confidence=cfg.ocr_min_confidence,
            )
            if (cfg.ocr_enabled and ocr_adapter is not None)
            else None
        )

        entities_by_img: dict[str, list[BikeEntity]] = {}
        for ent in all_entities:
            entities_by_img.setdefault(ent.image_id, []).append(ent)

        img_record_map = {r.image_id: r for r in all_det_records}
        pending_image_ids = [
            img_id
            for img_id, ents in entities_by_img.items()
            if any(
                (cfg.ocr_enabled and e.entity_id not in ocr_results)
                or (e.entity_id not in committed_feature_ids)
                for e in ents
            )
        ]

        total_ent_images = len(entities_by_img)
        already_done_imgs = total_ent_images - len(pending_image_ids)

        ocr_done_count = 0
        ocr_numbers_found = sum(1 for r in ocr_results.values() if r.best_number)
        emb_done_count = 0

        for step_idx, img_id in enumerate(pending_image_ids, start=1):
            check_cancel()
            ents = entities_by_img[img_id]
            det_rec = img_record_map[img_id]
            abs_img_path = input_root / Path(det_rec.source_path)

            need_ocr = [e for e in ents if cfg.ocr_enabled and e.entity_id not in ocr_results]
            need_emb = [e for e in ents if e.entity_id not in committed_feature_ids]

            oriented: Image.Image | None = None
            try:
                oriented = load_oriented_image(abs_img_path)

                if need_ocr and recognizer is not None:
                    new_ocr_rows: list[dict[str, Any]] = []
                    for ent in need_ocr:
                        try:
                            res = recognizer.recognize_entity(oriented, ent)
                        except Exception as exc:
                            res = EntityOCRResult(
                                entity_id=ent.entity_id,
                                image_id=ent.image_id,
                                best_number=None,
                                best_confidence=0.0,
                                candidates=(),
                                regions_checked=0,
                                status="error",
                                error=f"{type(exc).__name__}: {exc}",
                            )
                        if res.status == "ok":
                            ocr_results[ent.entity_id] = res
                            if res.best_number is not None:
                                ocr_numbers_found += 1
                            ocr_done_count += 1
                        new_ocr_rows.append(res.to_dict())
                    _append_jsonl_lines(entity_ocr_path, new_ocr_rows)

                if need_emb:
                    (
                        meta_rows,
                        full_mat,
                        liv_mat,
                        hel_mat,
                        suit_mat,
                        col_mat,
                    ) = extract_entity_features_for_image(
                        oriented,
                        need_emb,
                        embedder,
                        batch_size=cfg.embedding_batch_size,
                    )
                    feature_store.append_batch(
                        meta_rows,
                        full_vectors=full_mat,
                        livery_vectors=liv_mat,
                        helmet_vectors=hel_mat,
                        suit_vectors=suit_mat,
                        color_vectors=col_mat,
                    )
                    for e in need_emb:
                        committed_feature_ids.add(e.entity_id)
                        emb_done_count += 1
            finally:
                if oriented is not None:
                    oriented.close()

            emit(
                "OCR & Feature Extraction",
                3,
                already_done_imgs + step_idx,
                max(1, total_ent_images),
                f"Extracted OCR & multi-region features ({already_done_imgs + step_idx}/{total_ent_images} images)",
                stage_t0,
            )
            if step_idx % 100 == 0:
                gc.collect()

        update_stage(
            "ocr",
            "completed",
            {"newly_processed": ocr_done_count, "numbers_found": ocr_numbers_found},
        )
        update_stage(
            "embeddings",
            "completed",
            {"newly_embedded": emb_done_count, "total_entities": len(committed_feature_ids)},
        )

        # ------------------------------------------------------------------ #
        # Stage 4: Scalable Multi-Signal Clustering
        # ------------------------------------------------------------------ #
        check_cancel()
        stage_t0 = time.perf_counter()
        update_stage("clustering", "running")
        emit("Bike Clustering", 4, 0, 1, "Clustering bikes via FAISS + OCR fusion...", stage_t0)

        feature_matrices = feature_store.load_all()
        det_score_map = {e.entity_id: e.bike_score for e in all_entities}
        clustering: ScalableClusteringResult = cluster_entities_scalable(
            feature_matrices,
            ocr_results=ocr_results,
            detection_scores=det_score_map,
            config=cfg,
        )
        emit(
            "Bike Clustering",
            4,
            1,
            1,
            f"Identified {len(clustering.clusters)} bike clusters ({len(clustering.unsorted_entity_ids)} unsorted entities)",
            stage_t0,
        )
        update_stage(
            "clustering",
            "completed",
            {
                "cluster_count": len(clustering.clusters),
                "unsorted_entities": len(clustering.unsorted_entity_ids),
            },
        )

        # ------------------------------------------------------------------ #
        # Stage 5: Review State Initialization (Preserving Manual Edits)
        # ------------------------------------------------------------------ #
        check_cancel()
        stage_t0 = time.perf_counter()
        update_stage("review_state", "running")
        session = ReviewSession.build_from_pipeline(
            state_path=review_state_path,
            input_dir=input_root,
            output_dir=job_root,
            detection_records=all_det_records,
            entities=all_entities,
            ocr_results=ocr_results,
            clustering=clustering,
            duplicate_map=duplicate_map,
            preserve_existing=True,
        )
        emit("Review State", 5, 1, 1, "Saved persistent review state", stage_t0)
        update_stage("review_state", "completed", {"clusters": len(session.clusters)})

        # ------------------------------------------------------------------ #
        # Stage 6: Output Folders, CSV/JSON Reports & Contact Sheets
        # ------------------------------------------------------------------ #
        check_cancel()
        stage_t0 = time.perf_counter()
        update_stage("export", "running")
        emit("Exporting Outputs", 6, 0, 1, "Organizing folders, reports, and contact sheets...", stage_t0)
        export_summary: ExportSummary = export_outputs(
            session,
            copy_mode=cfg.copy_mode,
            generate_contact_sheets=cfg.generate_contact_sheets,
        )
        emit("Exporting Outputs", 6, 1, 1, "Export complete", stage_t0)
        update_stage("export", "completed", export_summary)

        state["status"] = "completed"
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        _save_state(state_path, state)

        return {
            "status": "completed",
            "job_dir": str(job_root),
            "review_state_path": str(review_state_path),
            "detection": det_summary,
            "entities_found": len(all_entities),
            "ocr_numbers_found": ocr_numbers_found,
            "clustering": {
                "cluster_count": len(session.clusters),
                "unsorted_entities": len(clustering.unsorted_entity_ids),
            },
            "export": export_summary.to_dict(),
        }

    except JobCancelledError:
        state["status"] = "cancelled"
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        _save_state(state_path, state)
        raise
    except Exception as exc:
        state["status"] = "failed"
        state["error"] = f"{type(exc).__name__}: {exc}"
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        _save_state(state_path, state)
        raise
