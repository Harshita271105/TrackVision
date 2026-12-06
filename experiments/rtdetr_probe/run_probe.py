"""
run_probe.py - Stage 3 of the RT-DETR probe: ONE real inference on ONE image (CPU).

Loads the cached RT-DETR checkpoint, runs it on a single image (loaded with the
project's EXIF-aware load_oriented_image), times each stage separately, prints
every detection, and saves a visualization to the output/ folder. The model runs
only once, so the timings are a single COLD run (they include one-off first-call
effects) and are not steady-state speed. Drawing and saving happen after the
timed section and are not measured.

Run from the repository root, for example:
    python experiments/rtdetr_probe/run_probe.py data/raw/race_01.jpeg
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from pathlib import Path
from typing import List

# Locate the repository root from this file (no hardcoded paths) so the production
# module can be imported. image_loader.py is not modified.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from image_loader import load_oriented_image  # noqa: E402
from probe_convert import detections_from_postprocess  # noqa: E402
from probe_draw import draw_detections  # noqa: E402
from probe_output import auto_display_scale, build_output_path, save_image  # noqa: E402
from probe_utils import (  # noqa: E402
    count_by_label,
    filter_detections,
    format_detection_line,
    resolve_class_ids,
)

logger = logging.getLogger("rtdetr_probe.run")

DEFAULT_MODEL_ID = "PekingU/rtdetr_r18vd"
DEFAULT_CLASSES = ("person", "motorbike")
DEFAULT_THRESHOLD = 0.3  # chosen for inspection (shows borderline detections), not a recommendation


def _probability(text: str) -> float:
    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def _ms(seconds: float) -> str:
    return f"{seconds * 1000:10.1f} ms"


def _positive_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be a positive, finite number")
    return value


def _display_path(path: Path) -> str:
    """Show a path relative to the repository root when possible."""
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run RT-DETR once on one image (CPU) and print the detections."
    )
    parser.add_argument("image", help="Path to one image")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Hugging Face checkpoint id")
    parser.add_argument(
        "--threshold",
        type=_probability,
        default=DEFAULT_THRESHOLD,
        help=f"Minimum score passed to post-processing (default {DEFAULT_THRESHOLD})",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=list(DEFAULT_CLASSES),
        help="Focus classes to summarise separately (default: person motorbike)",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow network access. Default: use only the local Hugging Face cache.",
    )
    parser.add_argument(
        "--no-vis", action="store_true", help="Do not save a visualization image"
    )
    parser.add_argument(
        "--draw-all",
        action="store_true",
        help="Draw every detection above the threshold (default: focus classes only)",
    )
    parser.add_argument(
        "--scale",
        type=_positive_float,
        default=None,
        help="Display enlargement for the saved image (default: automatic, long side "
        "about 800 px, never shrinks)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "output",
        help="Folder for saved images (default: the output/ folder in the repository root)",
    )
    return parser


def main(argv: List[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    local_only = not args.allow_download

    # Heavy imports are done here so that --help stays fast.
    import torch
    import transformers
    from transformers import RTDetrForObjectDetection, RTDetrImageProcessor

    print("== Environment ==")
    print(
        f"torch {torch.__version__} | transformers {transformers.__version__} | "
        f"CUDA available: {torch.cuda.is_available()} | torch threads: {torch.get_num_threads()}"
    )

    # ---- load model and processor (timed separately) ----------------------
    t0 = time.perf_counter()
    try:
        processor = RTDetrImageProcessor.from_pretrained(
            args.model_id, local_files_only=local_only
        )
        model = RTDetrForObjectDetection.from_pretrained(
            args.model_id, local_files_only=local_only
        )
    except Exception as exc:
        logger.error("Could not load %s: %s: %s", args.model_id, type(exc).__name__, exc)
        return 2
    model.eval()  # inference behaviour; from_pretrained usually does this already
    load_model_s = time.perf_counter() - t0

    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    _, missing = resolve_class_ids(id2label, args.classes)
    if missing:
        for name, suggestions in missing.items():
            hint = f" Similar labels: {', '.join(suggestions)}" if suggestions else ""
            logger.error("Class '%s' is not in the label map.%s", name, hint)
        return 2

    # ---- load the image through the existing, EXIF-aware loader -----------
    image_path = Path(args.image)
    t0 = time.perf_counter()
    try:
        image = load_oriented_image(image_path)
    except Exception as exc:
        logger.error("Could not load %s: %s: %s", image_path, type(exc).__name__, exc)
        return 2
    try:
        width, height = image.size
        rgb = image.convert("RGB")  # the model needs RGB; the loader is not modified
    finally:
        image.close()
    load_image_s = time.perf_counter() - t0

    # ---- single inference, each stage timed separately --------------------
    try:
        t0 = time.perf_counter()
        inputs = processor(images=rgb, return_tensors="pt")
        t1 = time.perf_counter()
        with torch.inference_mode():
            outputs = model(pixel_values=inputs["pixel_values"])
        t2 = time.perf_counter()
        with torch.inference_mode():
            results = processor.post_process_object_detection(
                outputs,
                threshold=args.threshold,
                target_sizes=torch.tensor([[height, width]]),  # (height, width) of the oriented image
            )
        t3 = time.perf_counter()
    except Exception as exc:
        logger.error("Inference failed: %s: %s", type(exc).__name__, exc)
        return 2

    if len(results) != 1:
        logger.error("Expected 1 post-processing result, got %d", len(results))
        return 2

    try:
        detections = filter_detections(
            detections_from_postprocess(results[0], id2label), allowed_labels=None, min_score=0.0
        )  # min_score 0 / no label filter: this only sorts by score, highest first
    except ValueError as exc:
        logger.error("Could not convert model output: %s", exc)
        return 2

    # ---- report -----------------------------------------------------------
    print("\n== Image ==")
    print(f"{image_path.name}   size (w x h) = {width} x {height}   (EXIF-corrected)")
    logits = getattr(outputs, "logits", None)
    if logits is not None:
        print(f"model output logits shape: {tuple(logits.shape)}  (batch, object queries, classes)")

    print("\n== Timings (single cold run: includes one-off first-call effects) ==")
    print(f"model + processor load : {_ms(load_model_s)}")
    print(f"image load             : {_ms(load_image_s)}")
    print(f"preprocessing          : {_ms(t1 - t0)}")
    print(f"forward pass           : {_ms(t2 - t1)}")
    print(f"post-processing        : {_ms(t3 - t2)}")
    print(f"pre + forward + post   : {_ms(t3 - t0)}")

    print(f"\n== Detections (score >= {args.threshold}) ==")
    if detections:
        print(f"{len(detections)} detection(s), highest score first; boxes are (x1, y1, x2, y2) in image pixels")
        for i, det in enumerate(detections, start=1):
            print(f"  {i:>2}. {format_detection_line(det)}")
    else:
        print(
            "0 detections at this threshold. That is a result for this image and threshold, "
            "not an error; try a lower --threshold (for example 0.1) to see weaker candidates."
        )

    print("\n== Summary ==")
    all_counts = count_by_label(detections)
    print("all classes  : " + (", ".join(f"{k} x{v}" for k, v in all_counts.items()) or "none"))
    focus_counts = count_by_label(filter_detections(detections, args.classes))
    print(
        f"focus classes ({', '.join(args.classes)}): "
        + (", ".join(f"{k} x{v}" for k, v in focus_counts.items()) or "none")
    )
    # ---- visualization (after the timed section; not measured) ---------------
    if not args.no_vis:
        to_draw = detections if args.draw_all else filter_detections(detections, args.classes)
        scale = args.scale if args.scale is not None else auto_display_scale(width, height)
        out_path = build_output_path(args.output_dir, image_path, args.threshold)
        try:
            annotated = draw_detections(rgb, to_draw, scale=scale)
            save_image(annotated, out_path)
        except Exception as exc:
            logger.error(
                "Could not save visualization to %s: %s: %s", out_path, type(exc).__name__, exc
            )
            return 2
        which = "all classes" if args.draw_all else "focus classes: " + ", ".join(args.classes)
        print("\n== Visualization ==")
        print(f"drew {len(to_draw)} box(es) ({which})")
        print(
            f"display scale x{scale:.2f} -> {annotated.size[0]} x {annotated.size[1]} px "
            "(display only; the coordinates above are in original image pixels)"
        )
        print(f"saved: {_display_path(out_path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())