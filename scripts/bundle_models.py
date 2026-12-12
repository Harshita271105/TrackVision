"""Copy cached local HuggingFace weights into models/ for standalone offline packaging."""

from __future__ import annotations

import shutil
from pathlib import Path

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
        raise FileNotFoundError(f"No local HuggingFace snapshots found for {model_id} in {snapshots_dir}")
    candidates = [p for p in snapshots_dir.iterdir() if p.is_dir() and (p / "config.json").is_file()]
    if not candidates:
        raise FileNotFoundError(f"No complete snapshot with config.json found in {snapshots_dir}")
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _copy_snapshot(src: Path, dst: Path) -> int:
    dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    for item in src.iterdir():
        if item.is_file():
            target = dst / item.name
            shutil.copy2(item.resolve(), target)
            copied += 1
    return copied


def bundle_models(repo_root: str | Path | None = None) -> dict[str, str]:
    enforce_offline_env()
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[1]

    det_src = _find_hf_snapshot(DEFAULT_DETECTOR_MODEL_ID)
    det_dst = root / "models" / "detection" / "rtdetr_r18vd"
    _copy_snapshot(det_src, det_dst)

    emb_src = _find_hf_snapshot(DEFAULT_EMBEDDER_MODEL_ID)
    emb_dst = root / "models" / "embeddings" / "dinov2-small"
    _copy_snapshot(emb_src, emb_dst)

    paths = ModelPaths.discover(root)
    readiness = paths.check_offline_readiness()
    return {
        "detector": str(det_dst),
        "embedder": str(emb_dst),
        "ocr": str(paths.ocr_models_dir),
        "readiness": str(readiness),
    }


if __name__ == "__main__":
    result = bundle_models()
    for k, v in result.items():
        print(f"{k}: {v}")
