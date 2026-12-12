"""Central configuration, device resolution, and offline model management for TrackVision."""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

DeviceChoice = Literal["auto", "cpu", "cuda"]
CopyMode = Literal["copy", "hardlink"]

DEFAULT_DETECTOR_MODEL_ID = "PekingU/rtdetr_r18vd"
DEFAULT_EMBEDDER_MODEL_ID = "facebook/dinov2-small"
DEFAULT_OCR_MODEL_SUBDIR = Path("models") / "ocr" / "easyocr"


def project_root() -> Path:
    """Return the runtime project root (handles PyInstaller frozen bundles)."""
    frozen_root = getattr(sys, "_MEIPASS", None)
    if frozen_root:
        return Path(frozen_root)
    return Path(__file__).resolve().parents[1]


def enforce_offline_env() -> None:
    """Ensure HuggingFace / Transformers never perform network calls at runtime."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def resolve_device(preference: DeviceChoice = "auto") -> str:
    """Resolve 'auto', 'cpu', or 'cuda' into a concrete PyTorch device string."""
    if preference not in ("auto", "cpu", "cuda"):
        raise ValueError(f"Unsupported device preference: {preference!r}")

    if preference == "cpu":
        return "cpu"

    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
    except Exception:
        cuda_ok = False

    if preference == "cuda" and not cuda_ok:
        return "cpu"
    return "cuda" if cuda_ok else "cpu"


def get_hardware_info() -> dict[str, Any]:
    """Inspect local CPU, RAM, and CUDA availability without side effects."""
    info: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "cpu_count": os.cpu_count() or 1,
        "cuda_available": False,
        "cuda_device_name": None,
        "total_ram_gb": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["cuda_device_name"] = torch.cuda.get_device_name(0)
    except Exception:
        info["torch_version"] = None

    if sys.platform == "win32":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                info["total_ram_gb"] = round(stat.ullTotalPhys / (1024**3), 2)
        except Exception:
            pass
    return info


@dataclass(frozen=True)
class ModelPaths:
    """Local paths/IDs for offline model weights.

    Checks bundled directories inside ``models/`` (or PyInstaller ``_MEIPASS``)
    first, falling back to HuggingFace local-cache identifiers with
    ``local_files_only=True``.
    """

    detector_model_id: str = DEFAULT_DETECTOR_MODEL_ID
    embedder_model_id: str = DEFAULT_EMBEDDER_MODEL_ID
    ocr_models_dir: Path = field(
        default_factory=lambda: project_root() / DEFAULT_OCR_MODEL_SUBDIR
    )

    @classmethod
    def discover(cls, root: str | Path | None = None) -> "ModelPaths":
        base = Path(root) if root is not None else project_root()

        bundled_det = base / "models" / "detection" / "rtdetr_r18vd"
        detector_id = (
            str(bundled_det)
            if (bundled_det / "config.json").is_file()
            else DEFAULT_DETECTOR_MODEL_ID
        )

        bundled_emb = base / "models" / "embeddings" / "dinov2-small"
        embedder_id = (
            str(bundled_emb)
            if (bundled_emb / "config.json").is_file()
            else DEFAULT_EMBEDDER_MODEL_ID
        )

        ocr_dir = base / DEFAULT_OCR_MODEL_SUBDIR
        if not ocr_dir.is_dir():
            # Fallback to user-level EasyOCR cache if bundled folder is absent
            user_ocr = Path.home() / ".EasyOCR" / "model"
            if user_ocr.is_dir():
                ocr_dir = user_ocr

        return cls(
            detector_model_id=detector_id,
            embedder_model_id=embedder_id,
            ocr_models_dir=ocr_dir,
        )

    def check_offline_readiness(self) -> dict[str, dict[str, Any]]:
        """Check whether required local model artifacts appear available."""
        ocr_files = (
            sorted(p.name for p in self.ocr_models_dir.glob("*.pth"))
            if self.ocr_models_dir.is_dir()
            else []
        )
        hf_hub = Path.home() / ".cache" / "huggingface" / "hub"

        def _hf_available(model_id: str) -> bool:
            p = Path(model_id)
            if p.is_dir() and (p / "config.json").is_file():
                return True
            cache_dir = hf_hub / ("models--" + model_id.replace("/", "--"))
            return cache_dir.is_dir() and any(cache_dir.rglob("config.json"))

        return {
            "detector": {
                "id_or_path": self.detector_model_id,
                "ready": _hf_available(self.detector_model_id),
            },
            "embedder": {
                "id_or_path": self.embedder_model_id,
                "ready": _hf_available(self.embedder_model_id),
            },
            "ocr": {
                "path": str(self.ocr_models_dir),
                "weights": ocr_files,
                "ready": len(ocr_files) >= 2,
            },
        }


@dataclass(frozen=True)
class SignalWeights:
    """Configurable weights for multi-signal bike identification."""

    full_bike: float = 0.35
    livery: float = 0.30
    helmet: float = 0.15
    suit: float = 0.12
    color: float = 0.08
    ocr_match_bonus: float = 0.30
    ocr_conflict_penalty: float = 0.50
    ocr_strong_confidence: float = 0.45


@dataclass(frozen=True)
class PipelineConfig:
    """Complete configuration for a TrackVision processing job."""

    recursive: bool = True
    deep_validate: bool = False
    device: DeviceChoice = "auto"
    detection_confidence: float = 0.30
    suppression_enabled: bool = True
    suppression_iou_threshold: float = 0.90
    suppression_ios_threshold: float = 0.92
    detection_batch_size: int = 4
    embedding_batch_size: int = 16
    ocr_min_confidence: float = 0.25
    ocr_enabled: bool = True
    expected_bike_count: int | None = None
    cluster_similarity_threshold: float = 0.78
    unsorted_confidence_threshold: float = 0.52
    min_cluster_size: int = 1
    knn_neighbors: int = 40
    copy_mode: CopyMode = "copy"
    generate_contact_sheets: bool = True
    weights: SignalWeights = field(default_factory=SignalWeights)

    def __post_init__(self) -> None:
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be 'auto', 'cpu', or 'cuda'")
        if self.copy_mode not in ("copy", "hardlink"):
            raise ValueError("copy_mode must be 'copy' or 'hardlink'")
        if not 0.0 < self.detection_confidence <= 1.0:
            raise ValueError("detection_confidence must be in (0, 1]")
        if self.detection_batch_size < 1 or self.embedding_batch_size < 1:
            raise ValueError("batch sizes must be >= 1")
        if self.expected_bike_count is not None and self.expected_bike_count < 1:
            raise ValueError("expected_bike_count must be positive or None")
        if not 0.0 <= self.cluster_similarity_threshold <= 1.0:
            raise ValueError("cluster_similarity_threshold must be in [0, 1]")
        if not 0.0 <= self.unsorted_confidence_threshold <= 1.0:
            raise ValueError("unsorted_confidence_threshold must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
