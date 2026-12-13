
"""Bundle locally cached models for TrackVision offline Windows builds."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

# Make the project root importable even when this file is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEFAULT_DETECTOR_MODEL_ID,
    DEFAULT_EMBEDDER_MODEL_ID,
    ModelPaths,
    enforce_offline_env,
)


def _find_hf_snapshot(model_id: str) -> Path:
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    repo_dir = hub_dir / ("models--" + model_id.replace("/", "--"))
    snapshots_dir = repo_dir / "snapshots"

    if not snapshots_dir.is_dir():
        raise FileNotFoundError(
            f"No Hugging Face cache found for {model_id}: {snapshots_dir}"
        )

    candidates = [
        p for p in snapshots_dir.iterdir()
        if p.is_dir() and (p / "config.json").is_file()
    ]

    if not candidates:
        raise FileNotFoundError(
            f"No valid model snapshot found for {model_id}"
        )

    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _copy_snapshot(src: Path, dst: Path) -> int:
    """Copy snapshot contents, resolving cached model symlinks."""
    if not src.is_dir():
        raise FileNotFoundError(f"Model snapshot not found: {src}")

    copied = 0

    for item in src.rglob("*"):
        if not item.is_file():
            continue

        relative = item.relative_to(src)
        target = dst / relative
        target.parent.mkdir(parents=True, exist_ok=True)

        shutil.copy2(item.resolve(), target)
        copied += 1

    if copied == 0:
        raise RuntimeError(f"No files copied from model snapshot: {src}")

    return copied


def bundle_models(
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Copy cached models into the project and verify local readiness."""
    enforce_offline_env()

    root = (
        Path(repo_root).resolve()
        if repo_root is not None
        else PROJECT_ROOT
    )

    print("Locating cached detector model...")
    detector_source = _find_hf_snapshot(DEFAULT_DETECTOR_MODEL_ID)

    print("Locating cached embedding model...")
    embedder_source = _find_hf_snapshot(DEFAULT_EMBEDDER_MODEL_ID)

    detector_target = root / "models" / "detection" / "rtdetr_r18vd"
    embedder_target = root / "models" / "embeddings" / "dinov2-small"

    print("Copying detector model...")
    detector_count = _copy_snapshot(detector_source, detector_target)

    print("Copying embedding model...")
    embedder_count = _copy_snapshot(embedder_source, embedder_target)

    paths = ModelPaths.discover(root)
    readiness = paths.check_offline_readiness()

    not_ready = [
        name for name, result in readiness.items()
        if not result.get("ready", False)
    ]

    if not_ready:
        raise RuntimeError(
            f"Offline model verification failed for: {not_ready}\n"
            f"Details: {readiness}"
        )

    return {
        "project_root": str(root),
        "detector": str(detector_target),
        "detector_files_copied": detector_count,
        "embedder": str(embedder_target),
        "embedder_files_copied": embedder_count,
        "ocr": str(paths.ocr_models_dir),
        "readiness": readiness,
    }


if __name__ == "__main__":
    result = bundle_models()

    print("\nTRACKVISION MODEL BUNDLE")
    print("=" * 50)

    for name, value in result.items():
        print(f"{name}: {value}")

    print("\nAll required offline models are ready.")
