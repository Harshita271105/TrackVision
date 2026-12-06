"""
check_labels_and_preprocessing.py - Stage 2A of the RT-DETR probe (NO inference).

Answers three questions before the model is ever run:
  1. Do the class names we care about exist in the checkpoint's label map?
  2. What preprocessing does the image processor apply?
  3. What does one real image look like after preprocessing
     (shape, dtype, value range, aspect-ratio change)?

It reads only the checkpoint's config and image-processor settings; it does not
load the model weights. By default it uses only the local Hugging Face cache, so
it also confirms that offline loading works.

Run from the repository root, for example:
    python experiments/rtdetr_probe/check_labels_and_preprocessing.py data/raw/race_01.jpeg
"""

from __future__ import annotations

import argparse
import difflib
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Locate the repository root from this file's location (no hardcoded paths) and
# make the production module importable. image_loader.py itself is not modified.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from image_loader import load_oriented_image  # noqa: E402

logger = logging.getLogger("rtdetr_probe.check")

DEFAULT_MODEL_ID = "PekingU/rtdetr_r18vd"
DEFAULT_CLASSES = ("person", "motorbike")

# Processor attributes to report. getattr() is used so a field that does not
# exist in this Transformers version is reported as missing instead of crashing.
PROCESSOR_FIELDS = (
    "do_resize",
    "size",
    "do_rescale",
    "rescale_factor",
    "do_normalize",
    "image_mean",
    "image_std",
    "do_pad",
    "format",
)


def resolve_class_ids(
    label_map: Dict[int, str], wanted: List[str]
) -> Tuple[Dict[str, int], Dict[str, List[str]]]:
    """Match wanted class names against a label map, case-insensitively.

    Returns (found, missing):
      found   - {wanted name: label id}
      missing - {wanted name: up to 3 similar label names, possibly empty}
    """
    by_name = {name.lower(): label_id for label_id, name in label_map.items()}
    found: Dict[str, int] = {}
    missing: Dict[str, List[str]] = {}
    for name in wanted:
        key = name.lower()
        if key in by_name:
            found[name] = by_name[key]
        else:
            missing[name] = difflib.get_close_matches(key, list(by_name), n=3, cutoff=0.4)
    return found, missing


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RT-DETR sanity check: label map and preprocessing (no inference)."
    )
    parser.add_argument("image", help="Path to one image to pass through preprocessing")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Hugging Face checkpoint id")
    parser.add_argument(
        "--classes",
        nargs="+",
        default=list(DEFAULT_CLASSES),
        help="Class names that must exist in the label map (default: person motorbike)",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow network access. Default: use only the local Hugging Face cache.",
    )
    parser.add_argument(
        "--list-labels", action="store_true", help="Print every label id and name"
    )
    return parser


def main(argv: List[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    local_only = not args.allow_download
    failures: List[str] = []

    # Heavy imports are done here so that --help stays fast.
    from transformers import AutoConfig, RTDetrImageProcessor

    # ---- 1. Label map ------------------------------------------------------
    print("== 1. Label map ==")
    try:
        config = AutoConfig.from_pretrained(args.model_id, local_files_only=local_only)
    except Exception as exc:  # network, cache or path problems
        logger.error("Could not load config for %s: %s: %s", args.model_id, type(exc).__name__, exc)
        return 2

    label_map = {int(k): str(v) for k, v in config.id2label.items()}
    print(f"Checkpoint: {args.model_id}")
    print(f"Number of labels: {len(label_map)}")
    if args.list_labels:
        for label_id in sorted(label_map):
            print(f"  {label_id:>3}: {label_map[label_id]}")

    found, missing = resolve_class_ids(label_map, args.classes)
    for name, label_id in found.items():
        print(f"PASS  '{name}' -> id {label_id} (label '{label_map[label_id]}')")
    for name, suggestions in missing.items():
        hint = f" Similar labels: {', '.join(suggestions)}" if suggestions else ""
        print(f"FAIL  '{name}' is not in the label map.{hint}")
        failures.append(f"label '{name}' missing")

    # ---- 2. Processor settings --------------------------------------------
    print("\n== 2. Image processor settings ==")
    try:
        processor = RTDetrImageProcessor.from_pretrained(
            args.model_id, local_files_only=local_only
        )
    except Exception as exc:
        logger.error("Could not load image processor: %s: %s", type(exc).__name__, exc)
        return 2
    for field_name in PROCESSOR_FIELDS:
        print(f"{field_name:>15}: {getattr(processor, field_name, '<not present>')}")

    # ---- 3. One image through preprocessing (no model) --------------------
    print("\n== 3. One image through preprocessing (no model is run) ==")
    image_path = Path(args.image)
    try:
        image = load_oriented_image(image_path)
    except Exception as exc:
        logger.error("Could not load %s: %s: %s", image_path, type(exc).__name__, exc)
        return 2

    try:
        in_w, in_h = image.size
        print(f"Image: {image_path.name}  mode={image.mode}  size (w x h) = {in_w} x {in_h}")
        rgb = image.convert("RGB")  # model input must be RGB; loader stays unchanged
        inputs = processor(images=rgb, return_tensors="pt")
    except Exception as exc:
        logger.error("Preprocessing failed: %s: %s", type(exc).__name__, exc)
        return 2
    finally:
        image.close()

    pixel_values = inputs["pixel_values"]
    print(f"pixel_values: shape={tuple(pixel_values.shape)}  dtype={pixel_values.dtype}")

    if pixel_values.ndim != 4 or pixel_values.shape[0] != 1 or pixel_values.shape[1] != 3:
        print("FAIL  expected shape (1, 3, H, W)")
        failures.append("unexpected tensor shape")
        out_h = out_w = None
    else:
        print("PASS  shape is (1, 3, H, W)")
        out_h, out_w = int(pixel_values.shape[2]), int(pixel_values.shape[3])

    import torch  # local import: only needed for the statistics below

    print(
        f"value range: min={float(pixel_values.min()):.4f}  "
        f"max={float(pixel_values.max()):.4f}  mean={float(pixel_values.mean()):.4f}"
    )
    if torch.isfinite(pixel_values).all():
        print("PASS  all values are finite")
    else:
        print("FAIL  tensor contains NaN or infinite values")
        failures.append("non-finite values")

    if out_h is not None:
        scale_x, scale_y = out_w / in_w, out_h / in_h
        print(f"Model input (w x h) = {out_w} x {out_h}")
        print(f"Resize factors: horizontal x{scale_x:.2f}, vertical x{scale_y:.2f}")
        if abs(scale_x - scale_y) / max(scale_x, scale_y) > 0.01:
            print("NOTE  the aspect ratio is NOT preserved by this resize (image is stretched).")
        if scale_x > 1 or scale_y > 1:
            print("NOTE  this image is being UPSCALED to the model input size.")

    # ---- Result ------------------------------------------------------------
    print()
    if failures:
        print(f"RESULT: {len(failures)} check(s) failed: {'; '.join(failures)}")
        return 1
    print("RESULT: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())