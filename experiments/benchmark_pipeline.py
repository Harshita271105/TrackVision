"""Reproducible offline benchmark of the TrackVision pipeline on real local hardware."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import PipelineConfig, enforce_offline_env, get_hardware_info, resolve_device
from src.pipeline.runner import load_offline_models, run_full_job


def _read_win_peak_mb() -> float | None:
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        proc = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(proc, ctypes.byref(counters), counters.cb):
            return round(counters.PeakWorkingSetSize / (1024 * 1024), 2)
    except Exception:
        return None
    return None


def main() -> int:
    enforce_offline_env()
    hw = get_hardware_info()
    cfg = PipelineConfig(
        device="auto",
        detection_batch_size=4,
        embedding_batch_size=16,
        ocr_enabled=True,
        generate_contact_sheets=True,
    )

    t_load0 = time.perf_counter()
    detector, ocr_adapter, embedder = load_offline_models(config=cfg)
    load_s = time.perf_counter() - t_load0

    def _prog(p):
        print(f"  [{p.stage}] {p.completed}/{p.total} ({p.elapsed_seconds:.1f}s) - {p.message}", flush=True)

    # 1. Real sample dataset in data/raw (9 images)
    raw_dir = REPO_ROOT / "data" / "raw"
    print("Benchmark 1: data/raw (9 images)...", flush=True)
    with tempfile.TemporaryDirectory() as tmp1:
        t0 = time.perf_counter()
        res_raw = run_full_job(
            input_dir=raw_dir,
            output_dir=Path(tmp1) / "job_raw",
            config=cfg,
            detector=detector,
            ocr_adapter=ocr_adapter,
            embedder=embedder,
            progress_callback=_prog,
        )
        raw_elapsed = time.perf_counter() - t0

    # 2. Upscaled realistic DSLR-sized test set (1280x853) derived from data/raw
    #    to measure full-resolution JPEG decode + RT-DETR + EasyOCR + DINOv2 cost.
    print("Benchmark 2: 1280x853 (9 images)...", flush=True)
    with tempfile.TemporaryDirectory() as tmp2:
        dslr_in = Path(tmp2) / "dslr_input"
        dslr_in.mkdir()
        for src in sorted(raw_dir.glob("*.jpeg")):
            with Image.open(src) as im:
                up = im.convert("RGB").resize((1280, 853), Image.Resampling.BICUBIC)
                up.save(dslr_in / src.name, format="JPEG", quality=90)
                up.close()

        t1 = time.perf_counter()
        res_dslr = run_full_job(
            input_dir=dslr_in,
            output_dir=Path(tmp2) / "job_dslr",
            config=cfg,
            detector=detector,
            ocr_adapter=ocr_adapter,
            embedder=embedder,
            progress_callback=_prog,
        )
        dslr_elapsed = time.perf_counter() - t1

    peak_mb = _read_win_peak_mb()

    report = {
        "hardware": hw,
        "resolved_device": resolve_device(cfg.device),
        "model_load_seconds": round(load_s, 3),
        "peak_working_set_mb": peak_mb,
        "data_raw_9_images": {
            "elapsed_seconds": round(raw_elapsed, 3),
            "images_per_second": round(9 / max(1e-6, raw_elapsed), 3),
            "result": res_raw,
        },
        "upscaled_1280x853_9_images": {
            "elapsed_seconds": round(dslr_elapsed, 3),
            "images_per_second": round(9 / max(1e-6, dslr_elapsed), 3),
            "projected_30k_hours_on_this_cpu": round((30000 / (9 / max(1e-6, dslr_elapsed))) / 3600.0, 2),
            "result": res_dslr,
        },
    }

    out_path = REPO_ROOT / "output" / "benchmark_full_pipeline.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
