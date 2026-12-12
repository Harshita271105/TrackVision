"""Original-preserving, non-destructive TrackVision output exporter."""

from __future__ import annotations

import csv
import json
import os
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.review.store import ReviewSession
from .contact_sheet import generate_cluster_contact_sheet


@dataclass(frozen=True)
class ExportSummary:
    """Counts and generated report paths for one TrackVision export."""

    export_root: str
    total_images: int
    assigned_single_bike_images: int
    multiple_bikes_images: int
    unsorted_images: int
    bike_folder_count: int
    contact_sheets_generated: int
    csv_manifest_path: str
    json_manifest_path: str
    summary_json_path: str
    copy_mode_used: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _allocate_export_root(requested_root: Path) -> Path:
    """Create a fresh export directory without deleting or reusing any prior export.

    Re-exports use a timestamped sibling directory when the requested directory
    already exists. This avoids destructive cleanup and works with Windows
    locations where inherited ACLs prohibit deleting existing directories.
    """
    requested_root = requested_root.resolve()
    requested_root.parent.mkdir(parents=True, exist_ok=True)

    try:
        requested_root.mkdir(exist_ok=False)
        return requested_root
    except FileExistsError:
        pass

    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    base = requested_root.with_name(f"{requested_root.name}_{timestamp}")

    candidate = base
    suffix = 2
    while True:
        try:
            candidate.mkdir(exist_ok=False)
            return candidate
        except FileExistsError:
            candidate = base.with_name(f"{base.name}_{suffix}")
            suffix += 1


def _verify_transfer(src: Path, dst: Path) -> None:
    """Raise if the exported file is missing or its byte size differs."""
    if not dst.is_file():
        raise OSError(f"Export verification failed: destination was not created: {dst}")

    source_size = src.stat().st_size
    destination_size = dst.stat().st_size
    if source_size != destination_size:
        raise OSError(
            "Export verification failed: file sizes differ for "
            f"'{src}' ({source_size} bytes) and '{dst}' ({destination_size} bytes)"
        )


def _transfer_file(src: Path, dst: Path, *, copy_mode: str) -> str:
    """Copy or hard-link a source file, without overwriting an existing output."""
    if not src.is_file():
        raise FileNotFoundError(f"Source image does not exist: {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        raise FileExistsError(f"Refusing to overwrite an existing export file: {dst}")

    if copy_mode == "hardlink":
        try:
            os.link(src, dst)
            _verify_transfer(src, dst)
            return "hardlink"
        except OSError:
            # Fall back to a regular copy if hard links are unavailable.
            # Do not remove an existing destination; that could destroy data.
            if dst.exists():
                raise

    shutil.copy2(src, dst)
    _verify_transfer(src, dst)
    return "copy"


def _unique_dest_path(folder: Path, filename: str, used_names: set[str]) -> Path:
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    candidate = filename
    counter = 2
    while candidate.lower() in used_names:
        candidate = f"{stem}_{counter}{suffix}"
        counter += 1
    used_names.add(candidate.lower())
    return folder / candidate


def export_outputs(
    session: ReviewSession,
    export_root: str | Path | None = None,
    *,
    copy_mode: str = "copy",
    generate_contact_sheets: bool = True,
) -> ExportSummary:
    """Export reviewed bike folders, reports, and contact sheets safely.

    Source files are never moved, modified, or deleted. Existing exports are
    never cleared: when the requested output directory already exists, a new
    timestamped sibling directory is allocated and returned in ``summary``.
    Every transferred image is checked for destination existence and matching
    byte size before its path is recorded in the manifest.
    """
    if copy_mode not in ("copy", "hardlink"):
        raise ValueError("copy_mode must be 'copy' or 'hardlink'")

    input_root = Path(session.input_dir)
    requested_root = (
        Path(export_root)
        if export_root is not None
        else Path(session.output_dir) / "TrackVision_Output"
    )
    dest_root = _allocate_export_root(requested_root)

    reports_dir = dest_root / "Reports"
    sheets_dir = dest_root / "Contact_Sheets"
    reports_dir.mkdir(parents=True, exist_ok=True)
    if generate_contact_sheets:
        sheets_dir.mkdir(parents=True, exist_ok=True)

    used_names_by_folder: dict[str, set[str]] = {}
    manifest_rows: list[dict[str, Any]] = []
    cluster_sheet_items: dict[str, list[tuple[Path, str, str]]] = {}
    missing_source_files: list[str] = []

    single_bike_count = 0
    multi_bike_count = 0
    unsorted_count = 0
    actual_modes: set[str] = set()

    ordered_images = sorted(
        session.images.values(),
        key=lambda im: (im.relative_path.lower(), im.image_id),
    )

    for img in ordered_images:
        folder_name, assigned_cids = session.image_routing(img.image_id)
        ents = session.entities_for_image(img.image_id)

        src_path = input_root / Path(img.relative_path)
        exported_rel: str | None = None

        if src_path.is_file():
            target_folder = dest_root / folder_name
            used_set = used_names_by_folder.setdefault(folder_name, set())
            dst_path = _unique_dest_path(target_folder, img.filename, used_set)
            used_mode = _transfer_file(src_path, dst_path, copy_mode=copy_mode)
            actual_modes.add(used_mode)
            exported_rel = dst_path.relative_to(dest_root).as_posix()
        else:
            missing_source_files.append(str(src_path))

        if len(assigned_cids) >= 2:
            multi_bike_count += 1
        elif len(assigned_cids) == 1:
            single_bike_count += 1
        else:
            unsorted_count += 1

        det_conf = max((e.detection_confidence for e in ents), default=0.0)
        id_conf = max((e.identification_confidence for e in ents), default=0.0)

        ocr_nums: list[str] = []
        best_ocr_conf = 0.0
        for e in ents:
            if e.ocr_number:
                ocr_nums.append(e.ocr_number)
                best_ocr_conf = max(best_ocr_conf, e.ocr_confidence)
            elif e.cluster_id and e.cluster_id in session.clusters:
                cluster_number = session.clusters[e.cluster_id].race_number
                if cluster_number:
                    ocr_nums.append(cluster_number)

        unique_nums = list(dict.fromkeys(ocr_nums))
        recognized_num = ";".join(unique_nums) if unique_nums else ""
        assigned_id_str = ";".join(assigned_cids) if assigned_cids else ""

        manifest_rows.append(
            {
                "original_filename": img.filename,
                "original_relative_path": img.relative_path,
                "assigned_bike_id": assigned_id_str,
                "assigned_bike_ids": list(assigned_cids),
                "recognized_race_number": recognized_num,
                "detection_confidence": round(det_conf, 4),
                "identification_confidence": round(id_conf, 4),
                "ocr_confidence": round(best_ocr_conf, 4),
                "cluster_assignment": folder_name,
                "processing_status": img.processing_status,
                "review_status": img.review_status,
                "exported_relative_path": exported_rel,
                "export_file_verified": exported_rel is not None,
                "is_duplicate_content": img.is_duplicate_content,
                "duplicate_of": img.duplicate_of,
                "error": img.error,
            }
        )

        if generate_contact_sheets and src_path.is_file():
            for cid in assigned_cids:
                badge_parts: list[str] = []
                if recognized_num:
                    badge_parts.append(f"#{recognized_num}")
                badge_parts.append(f"id:{id_conf:.0%}")
                if len(assigned_cids) >= 2:
                    badge_parts.append("multi")
                cluster_sheet_items.setdefault(cid, []).append(
                    (src_path, img.filename, " ".join(badge_parts))
                )
            if not assigned_cids and img.processing_status != "error":
                cluster_sheet_items.setdefault("Unsorted", []).append(
                    (src_path, img.filename, f"{img.processing_status}")
                )

    sheets_created = 0
    if generate_contact_sheets:
        for cid, cluster in sorted(session.clusters.items()):
            items = cluster_sheet_items.get(cid, [])
            if not items:
                continue
            number_text = f"Race #{cluster.race_number} | " if cluster.race_number else ""
            subtitle = (
                f"{number_text}{len(items)} photo(s) | "
                f"Mean confidence: {cluster.mean_confidence:.1%} | "
                f"Folder: {cluster.folder_name}"
            )
            out_sheet = sheets_dir / f"{cluster.folder_name}_contact_sheet.jpg"
            result = generate_cluster_contact_sheet(
                title=cluster.display_name,
                subtitle=subtitle,
                image_items=items,
                output_path=out_sheet,
            )
            if result is not None:
                sheets_created += 1

        unsorted_items = cluster_sheet_items.get("Unsorted", [])
        if unsorted_items:
            result = generate_cluster_contact_sheet(
                title="Unsorted",
                subtitle=f"{len(unsorted_items)} low-confidence or ungrouped photo(s)",
                image_items=unsorted_items,
                output_path=sheets_dir / "Unsorted_contact_sheet.jpg",
            )
            if result is not None:
                sheets_created += 1

    csv_path = reports_dir / "manifest.csv"
    csv_fields = [
        "original_filename",
        "original_relative_path",
        "assigned_bike_id",
        "recognized_race_number",
        "detection_confidence",
        "identification_confidence",
        "ocr_confidence",
        "cluster_assignment",
        "processing_status",
        "review_status",
        "exported_relative_path",
        "export_file_verified",
        "is_duplicate_content",
        "duplicate_of",
        "error",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for row in manifest_rows:
            writer.writerow({key: row.get(key) for key in csv_fields})

    generated_at = datetime.now(timezone.utc).isoformat()
    json_path = reports_dir / "manifest.json"
    json_payload = {
        "schema_version": 1,
        "generated_at": generated_at,
        "input_dir": session.input_dir,
        "export_dir": str(dest_root),
        "total_images": len(manifest_rows),
        "records": manifest_rows,
    }
    json_path.write_text(
        json.dumps(json_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    assigned_confs = [
        row["identification_confidence"]
        for row in manifest_rows
        if row["assigned_bike_id"]
    ]
    low_conf_count = sum(1 for confidence in assigned_confs if confidence < 0.65)
    error_count = sum(1 for row in manifest_rows if row["processing_status"] == "error")
    no_bike_count = sum(1 for row in manifest_rows if row["processing_status"] == "no_bike")
    reviewed_count = sum(1 for row in manifest_rows if row["review_status"] == "manual")

    mode_used = (
        "hardlink"
        if actual_modes == {"hardlink"}
        else (
            "mixed"
            if len(actual_modes) > 1
            else (next(iter(actual_modes), copy_mode))
        )
    )

    summary = ExportSummary(
        export_root=str(dest_root),
        total_images=len(manifest_rows),
        assigned_single_bike_images=single_bike_count,
        multiple_bikes_images=multi_bike_count,
        unsorted_images=unsorted_count,
        bike_folder_count=len(session.clusters),
        contact_sheets_generated=sheets_created,
        csv_manifest_path=str(csv_path),
        json_manifest_path=str(json_path),
        summary_json_path=str(reports_dir / "summary.json"),
        copy_mode_used=mode_used,
    )

    summary_payload = {
        **summary.to_dict(),
        "generated_at": generated_at,
        "uncertainty_and_status": {
            "errors": error_count,
            "no_bike_detected": no_bike_count,
            "manually_reviewed_images": reviewed_count,
            "low_confidence_assigned_images": low_conf_count,
            "mean_assigned_confidence": (
                round(sum(assigned_confs) / len(assigned_confs), 4)
                if assigned_confs
                else 0.0
            ),
            "min_assigned_confidence": (
                round(min(assigned_confs), 4) if assigned_confs else 0.0
            ),
        },
        "missing_source_files": missing_source_files,
        "clusters": [
            {
                "cluster_id": cluster.cluster_id,
                "folder_name": cluster.folder_name,
                "display_name": cluster.display_name,
                "race_number": cluster.race_number,
                "rider_name": cluster.rider_name,
                "mean_confidence": round(cluster.mean_confidence, 4),
                "entity_count": len(session.entities_for_cluster(cluster.cluster_id)),
            }
            for cluster in sorted(session.clusters.values(), key=lambda item: item.cluster_id)
        ],
    }
    (reports_dir / "summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Written last: its presence signals that the export completed.
    export_status = {
        "status": "complete",
        "generated_at": generated_at,
        "export_root": str(dest_root),
        "total_images": len(manifest_rows),
        "verified_files": sum(1 for row in manifest_rows if row["export_file_verified"]),
        "missing_source_files": len(missing_source_files),
        "copy_mode_used": mode_used,
    }
    (reports_dir / "export_status.json").write_text(
        json.dumps(export_status, indent=2) + "\n",
        encoding="utf-8",
    )

    return summary
