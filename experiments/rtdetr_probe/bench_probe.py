"""
bench_probe.py - Stage 3B-2, step 4: repeatable RT-DETR CPU benchmark on ONE image.

Loads the RT-DETR processor and model ONCE, loads the image once (EXIF-corrected with the
project's load_oriented_image, converted to RGB and kept in memory), then calls
run_benchmark from probe_timing: a configurable number of warm-up runs followed by a
configurable number of measured runs. Every run performs the operations and timing
boundaries of the timed section of run_probe.py:

    preprocessing    processor(images=rgb, return_tensors="pt")
    forward pass     model(pixel_values=inputs["pixel_values"])           [torch.inference_mode()]
    post-processing  processor.post_process_object_detection(outputs, threshold=...,
                         target_sizes=torch.tensor([[height, width]]))     [torch.inference_mode()]

The only difference is that each stage is called through a small function, which adds one
Python function call per stage inside the timed region.

Nothing is optimised or tuned: the model, preprocessing, threshold and PyTorch thread
settings are used exactly as run_probe.py uses them (thread counts are only read and
reported). Visualization and image saving are not part of this script, so they cannot
affect the timings.

Timed (statistics):  preprocessing, forward, post-processing, total (their sum, as in
                     run_probe.py), and with --time-image-load also image_load and
                     end_to_end (image load + total).
Not timed:           model/processor load and the setup image load (reported separately),
                     memory checkpoints, the per-run detection conversion and fingerprint,
                     progress output.

Run from the repository root, for example:
    python experiments/rtdetr_probe/bench_probe.py data/raw/race_01.jpeg
    python experiments/rtdetr_probe/bench_probe.py data/raw/race_01.jpeg --warmup 2 --iterations 10 --label baseline --json output/bench_baseline.json

Exit codes: 0 success, 2 error (bad input, load/inference/JSON failure), 130 interrupted.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Locate the repository root from this file (no hardcoded paths) so the production
# module can be imported. image_loader.py is not modified.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from image_loader import load_oriented_image  # noqa: E402
from probe_convert import detections_from_postprocess  # noqa: E402
from probe_memory import (  # noqa: E402
    MemoryMeasurementError,
    MemorySnapshot,
    format_bytes,
    format_delta,
    is_supported,
    memory_difference,
    read_process_memory,
)
from probe_stats import build_stage_report, format_stats_table, summarize  # noqa: E402
from probe_timing import Run, detection_fingerprint, run_benchmark  # noqa: E402
from probe_utils import Detection, filter_detections, format_detection_line  # noqa: E402

logger = logging.getLogger("rtdetr_probe.bench")

DEFAULT_MODEL_ID = "PekingU/rtdetr_r18vd"
DEFAULT_THRESHOLD = 0.3  # same default as run_probe.py
DEFAULT_WARMUP = 2
DEFAULT_ITERATIONS = 10
SCHEMA_VERSION = 1
SHOWN_DETECTIONS = 5  # detections printed on screen (all of them go into the JSON file)


# --------------------------------------------------------------------------- #
# Command-line argument types
# --------------------------------------------------------------------------- #
def _probability(text: str) -> float:
    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return value


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Repeatable CPU benchmark of RT-DETR on one image "
        "(warm-up runs, measured runs, per-stage statistics, memory checkpoints)."
    )
    parser.add_argument("image", help="Path to one image to benchmark")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Hugging Face checkpoint id")
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow network access. Default: use only the local Hugging Face cache.",
    )
    parser.add_argument(
        "--threshold",
        type=_probability,
        default=DEFAULT_THRESHOLD,
        help=f"Minimum score passed to post-processing (default {DEFAULT_THRESHOLD}, "
        "the same as run_probe.py)",
    )
    parser.add_argument(
        "--warmup",
        type=_non_negative_int,
        default=DEFAULT_WARMUP,
        help=f"Warm-up runs, recorded but excluded from the statistics (default {DEFAULT_WARMUP})",
    )
    parser.add_argument(
        "--iterations",
        type=_positive_int,
        default=DEFAULT_ITERATIONS,
        help=f"Measured runs (default {DEFAULT_ITERATIONS})",
    )
    parser.add_argument(
        "--time-image-load",
        action="store_true",
        help="Reload and convert the image inside every run and report image_load and "
        "end_to_end as extra timed stages (the OS file cache makes repeat reads faster "
        "than a first read)",
    )
    parser.add_argument(
        "--no-memory", action="store_true", help="Skip the process-memory checkpoints"
    )
    parser.add_argument("--label", default=None, help="Free-text tag stored in the report, e.g. baseline")
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        metavar="PATH",
        help="Also write environment, configuration, raw per-run timings, statistics, "
        "memory checkpoints and fingerprint information to this JSON file",
    )
    return parser


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _ms(seconds: float) -> str:
    return f"{seconds * 1000:9.1f} ms"


def _display_path(path: Path) -> str:
    """Show a path relative to the repository root when possible."""
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _cpu_name() -> str:
    """CPU name from the Windows registry when available, else platform.processor()."""
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as key:
                name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            name = str(name).strip()
            if name:
                return name
        except (ImportError, OSError):
            pass
    return platform.processor() or platform.machine() or "unknown"


def _environment(torch: Any, transformers: Any) -> Dict[str, Any]:
    """Read-only description of the machine and library versions (nothing is changed)."""
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": _cpu_name(),
        "logical_cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
    }


def _check_json_target(path: Optional[Path]) -> Optional[str]:
    """Return a problem description if the JSON file could not be written, else None.

    Checked before the (long) benchmark runs so that a bad path fails immediately.
    """
    if path is None:
        return None
    if path.is_dir():
        return f"--json path is a directory: {path}"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return f"cannot create the folder for --json ({path.parent}): {exc}"
    if not os.access(path.parent, os.W_OK):
        return f"the folder for --json is not writable: {path.parent}"
    if path.exists() and not os.access(path, os.W_OK):
        return f"--json file exists and is not writable: {path}"
    return None


class _MemoryTracker:
    """Takes named memory checkpoints; never raises, and records why it is inactive."""

    def __init__(self, enabled: bool) -> None:
        self.snapshots: List[Tuple[str, MemorySnapshot]] = []
        self.note: Optional[str] = None
        self._active = False
        if not enabled:
            self.note = "disabled with --no-memory"
        elif not is_supported():
            self.note = f"not available on this platform ({sys.platform}); Windows only"
        else:
            self._active = True

    def checkpoint(self, name: str) -> None:
        if not self._active:
            return
        try:
            self.snapshots.append((name, read_process_memory()))
        except MemoryMeasurementError as exc:
            self._active = False
            self.note = f"memory measurement stopped at checkpoint {name!r}: {exc}"
            logger.warning("%s", self.note)


class _PerRunHook:
    """Passed to run_benchmark as `fingerprint`.

    run_benchmark calls it once per run AFTER that run's last clock read, so everything
    here (detection conversion, fingerprint, memory checkpoint, progress output) happens
    between runs and outside the timed section. It records the detection count of every
    run, keeps the detections of the first run, and takes the "after_warmup" checkpoint
    when the last warm-up run has finished.
    """

    def __init__(
        self, id2label: Dict[int, str], warmup: int, iterations: int, tracker: _MemoryTracker
    ) -> None:
        self._id2label = id2label
        self._warmup = warmup
        self._total = warmup + iterations
        self._tracker = tracker
        self._runs_done = 0
        self.counts: List[int] = []
        self.first_detections: Optional[List[Detection]] = None

    def __call__(self, results: Any) -> str:
        if len(results) != 1:
            raise ValueError(f"expected 1 post-processing result, got {len(results)}")
        detections = detections_from_postprocess(results[0], self._id2label)
        self.counts.append(len(detections))
        if self.first_detections is None:
            # Sorted by score, highest first, exactly as run_probe.py lists them.
            self.first_detections = filter_detections(detections, allowed_labels=None, min_score=0.0)
        self._runs_done += 1
        if self._runs_done == self._warmup:
            self._tracker.checkpoint("after_warmup")
        phase = "warm-up" if self._runs_done <= self._warmup else "measured"
        print(f"  run {self._runs_done}/{self._total} ({phase}) finished", flush=True)
        return detection_fingerprint(detections)


# --------------------------------------------------------------------------- #
# Report text and JSON
# --------------------------------------------------------------------------- #
def _run_line(run: Run) -> str:
    parts = []
    if run.image_load is not None:
        parts.append(f"image load {_ms(run.image_load)}")
    parts += [
        f"preprocessing {_ms(run.preprocessing)}",
        f"forward {_ms(run.forward)}",
        f"post-processing {_ms(run.postprocessing)}",
        f"total {_ms(run.total)}",
    ]
    return " | ".join(parts)


def _memory_lines(snapshots: List[Tuple[str, MemorySnapshot]], time_image_load: bool) -> List[str]:
    width = max(len(name) for name, _ in snapshots)
    lines = [
        f"{'checkpoint':<{width}}  {'working set':>12}  {'peak working set':>16}  {'private usage':>13}"
    ]
    for name, snap in snapshots:
        lines.append(
            f"{name:<{width}}  {format_bytes(snap.working_set):>12}  "
            f"{format_bytes(snap.peak_working_set):>16}  {format_bytes(snap.private_usage):>13}"
        )
    lines.append("")
    lines.append("change between consecutive checkpoints:")
    for (prev_name, prev), (name, snap) in zip(snapshots, snapshots[1:]):
        lines.append(f"  {prev_name} -> {name}: {format_delta(memory_difference(prev, snap))}")

    by_name = dict(snapshots)
    before, after = by_name.get("after_image_load"), by_name.get("after_measured")
    if before is not None and after is not None:
        rise = after.peak_working_set - before.peak_working_set
        scope = "warm-up and measured runs" + (" (including image decoding)" if time_image_load else "")
        lines.append("")
        if rise > 0:
            lines.append(
                f"The peak working set rose by {format_bytes(rise)} during the {scope}: "
                "inference raised the process peak."
            )
        else:
            lines.append(
                f"The peak working set did not rise during the {scope}: inference stayed at or "
                "below the peak already reached by import, model load or image load."
            )
    lines.append(
        "Figures are for the whole process (Python, libraries, model, image); memory that "
        "was freed may not be returned to Windows."
    )
    return lines


def _detections_json(detections: Optional[List[Detection]]) -> List[Dict[str, Any]]:
    return [
        {"label_id": d.label_id, "label": d.label, "score": d.score, "box": list(d.box)}
        for d in (detections or [])
    ]


def _write_json(path: Path, report: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: List[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    local_only = not args.allow_download

    # Cheap checks first, so that a typo fails in milliseconds and not after a model load.
    image_path = Path(args.image)
    if not image_path.is_file():
        logger.error("Image file not found: %s", image_path)
        return 2
    problem = _check_json_target(args.json)
    if problem:
        logger.error("%s", problem)
        return 2

    tracker = _MemoryTracker(enabled=not args.no_memory)

    # Heavy imports are done here so that --help stays fast.
    try:
        import torch
        import transformers
        from transformers import RTDetrForObjectDetection, RTDetrImageProcessor
    except ImportError as exc:
        logger.error("Could not import torch/transformers: %s", exc)
        return 2
    tracker.checkpoint("after_imports")

    environment = _environment(torch, transformers)
    print("== Environment ==")
    print(f"python {environment['python']} | {environment['platform']}")
    print(f"CPU: {environment['cpu']} ({environment['logical_cpu_count']} logical cores)")
    print(f"torch {environment['torch']} | transformers {environment['transformers']}")
    print(
        f"CUDA available: {environment['cuda_available']} | torch threads: "
        f"{environment['torch_threads']} | torch interop threads: {environment['torch_interop_threads']} "
        "(read only, not changed)"
    )
    print("\n== Configuration ==")
    print(f"image: {_display_path(image_path)}")
    print(f"model: {args.model_id} | threshold {args.threshold} | local files only: {local_only}")
    print(
        f"warm-up runs {args.warmup} | measured runs {args.iterations} | "
        f"image load timed per run: {'yes' if args.time_image_load else 'no'}"
    )
    if args.label:
        print(f"label: {args.label}")

    # ---- load model and processor once (same calls as run_probe.py) --------
    t0 = time.perf_counter()
    try:
        processor = RTDetrImageProcessor.from_pretrained(args.model_id, local_files_only=local_only)
        model = RTDetrForObjectDetection.from_pretrained(args.model_id, local_files_only=local_only)
    except Exception as exc:
        logger.error("Could not load %s: %s: %s", args.model_id, type(exc).__name__, exc)
        return 2
    model.eval()  # inference behaviour; from_pretrained usually does this already
    load_model_s = time.perf_counter() - t0
    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    tracker.checkpoint("after_model_load")

    # ---- load the image through the existing, EXIF-aware loader ------------
    def load_rgb():
        """load_oriented_image + RGB conversion, exactly as run_probe.py does it."""
        image = load_oriented_image(image_path)
        try:
            return image.convert("RGB")  # the model needs RGB; the loader is not modified
        finally:
            image.close()

    t0 = time.perf_counter()
    try:
        rgb = load_rgb()
    except Exception as exc:
        logger.error("Could not load %s: %s: %s", image_path, type(exc).__name__, exc)
        return 2
    load_image_s = time.perf_counter() - t0
    width, height = rgb.size
    tracker.checkpoint("after_image_load")
    if args.time_image_load:
        del rgb  # every run reloads the image; do not keep a second copy alive

    # ---- the three timed stages: the same calls as run_probe.py ------------
    def preprocess(image):
        return processor(images=image, return_tensors="pt")

    def forward(inputs):
        with torch.inference_mode():
            return model(pixel_values=inputs["pixel_values"])

    def postprocess(outputs):
        with torch.inference_mode():
            return processor.post_process_object_detection(
                outputs,
                threshold=args.threshold,
                target_sizes=torch.tensor([[height, width]]),  # (height, width) of the oriented image
            )

    hook = _PerRunHook(id2label, args.warmup, args.iterations, tracker)
    if args.warmup == 0:
        tracker.checkpoint("after_warmup")  # nothing to warm up: same moment as before the runs

    source_args: Dict[str, Any] = {"load": load_rgb} if args.time_image_load else {"source": rgb}
    print(f"\nRunning {args.warmup} warm-up + {args.iterations} measured runs (CPU, this can take a while)...")
    try:
        result = run_benchmark(
            preprocess=preprocess,
            forward=forward,
            postprocess=postprocess,
            warmup=args.warmup,
            iterations=args.iterations,
            fingerprint=hook,
            **source_args,
        )
    except KeyboardInterrupt:
        logger.error("Interrupted; no results were produced")
        return 130
    except Exception as exc:
        logger.error("Benchmark failed: %s: %s", type(exc).__name__, exc)
        return 2
    tracker.checkpoint("after_measured")

    try:
        samples = result.stage_samples()
        stats = {stage: summarize(values) for stage, values in samples.items()}
        stage_report = build_stage_report(samples)
        table = format_stats_table(stats, unit="ms")
    except (TypeError, ValueError) as exc:
        logger.error("Could not summarise the timings: %s", exc)
        return 2

    # ---- report -------------------------------------------------------------
    print("\n== Setup (not part of the statistics below) ==")
    print(f"image: {image_path.name}   size (w x h) = {width} x {height}   (EXIF-corrected)")
    print(f"model + processor load : {_ms(load_model_s)}")
    print(f"image load (setup)     : {_ms(load_image_s)}")

    print("\n== Warm-up runs (excluded from the statistics) ==")
    if result.warmup:
        for index, run in enumerate(result.warmup, start=1):
            print(f"warm-up {index}: {_run_line(run)}")
    else:
        print("none")

    print(f"\n== Measured runs (n = {args.iterations}) ==")
    print(table)
    print("total = preprocessing + forward + post-processing (run_probe.py's 'pre + forward + post').")
    if args.time_image_load:
        print("end_to_end = image_load + total. image_load benefits from the OS file cache after the first read.")
    mean_total = stats["total"].mean
    if mean_total > 0:
        print(
            f"Derived: 1 / mean total = {1.0 / mean_total:.3f} images per second "
            f"(inference only, one image repeated; arithmetic on these runs, not a forecast)."
        )
        if args.time_image_load and stats["end_to_end"].mean > 0:
            print(f"Derived: 1 / mean end_to_end = {1.0 / stats['end_to_end'].mean:.3f} images per second.")

    identical = result.fingerprints_identical()
    all_prints = [run.fingerprint for run in result.warmup + result.measured]
    print(f"\n== Consistency (threshold {args.threshold}) ==")
    if identical:
        print(f"detection fingerprints identical across all {len(all_prints)} runs (warm-up included): YES")
        print(f"fingerprint: {all_prints[0]}")
    else:
        print(f"detection fingerprints identical across all {len(all_prints)} runs (warm-up included): NO")
        print(f"WARNING: {len(set(all_prints))} different fingerprints seen; the runs did not all produce the same detections.")
    if len(set(hook.counts)) == 1:
        print(f"detections above the threshold: {hook.counts[0]} (the same in every run)")
    else:
        print(f"detections above the threshold varied between runs: {sorted(set(hook.counts))}")
    print(
        "The fingerprint (scores rounded to 4 decimals, boxes to 1) shows that this benchmark "
        "repeated the same computation.\nIt does not prove that it matches run_probe.py: compare the "
        "detection count above with run_probe.py at the same threshold (supporting evidence only)."
    )
    first = hook.first_detections or []
    shown = first[:SHOWN_DETECTIONS]
    if shown:
        suffix = f" (top {len(shown)} of {len(first)}, highest score first)" if len(first) > len(shown) else ""
        print(f"first-run detections{suffix}:")
        for index, det in enumerate(shown, start=1):
            print(f"  {index:>2}. {format_detection_line(det)}")

    print("\n== Memory checkpoints ==")
    if tracker.snapshots:
        for line in _memory_lines(tracker.snapshots, args.time_image_load):
            print(line)
    if tracker.note:
        print(f"memory: {tracker.note}")

    # ---- JSON ---------------------------------------------------------------
    if args.json is not None:
        report: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "label": args.label,
            "units": {"time": "seconds", "memory": "bytes"},
            "environment": environment,
            "configuration": {
                "image": _display_path(image_path),
                "model_id": args.model_id,
                "local_files_only": local_only,
                "threshold": args.threshold,
                "warmup": args.warmup,
                "iterations": args.iterations,
                "time_image_load": args.time_image_load,
                "memory_enabled": not args.no_memory,
            },
            "image": {"name": image_path.name, "width": width, "height": height},
            "setup": {"model_and_processor_load_s": load_model_s, "image_load_s": load_image_s},
            "warmup_runs": [dataclasses.asdict(run) for run in result.warmup],
            "measured_runs": [dataclasses.asdict(run) for run in result.measured],
            "stages": stage_report,
            "consistency": {
                "fingerprints_identical": identical,
                "fingerprints_per_run": all_prints,
                "detection_counts_per_run": hook.counts,
                "first_run_detections": _detections_json(hook.first_detections),
                "note": "Shows repeatability within this benchmark only; it does not prove "
                "parity with run_probe.py (compare detection counts at the same threshold).",
            },
            "memory": {
                "available": bool(tracker.snapshots),
                "note": tracker.note,
                "checkpoints": [
                    {"name": name, **dataclasses.asdict(snap)} for name, snap in tracker.snapshots
                ],
            },
        }
        try:
            _write_json(args.json, report)
        except (OSError, TypeError, ValueError) as exc:
            logger.error("Could not write %s: %s: %s", args.json, type(exc).__name__, exc)
            return 2
        print(f"\nJSON report saved: {_display_path(args.json)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())