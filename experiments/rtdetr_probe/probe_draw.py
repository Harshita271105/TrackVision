"""
probe_draw.py - Pillow drawing helper for the RT-DETR probe (Stage 2C).

Draws detection boxes and labels on a copy of an image. No model, no file I/O.
Detections are in ORIGINAL-image pixels; `scale` only enlarges the picture for
display, and boxes are scaled by the same factors so they stay aligned.
"""

from __future__ import annotations

import math
from typing import Iterable, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

from probe_utils import Detection, scale_box

RGB = Tuple[int, int, int]

# One colour per label id (wraps around). All are dark/mid tones so white text
# stays readable on the label strip.
PALETTE: List[RGB] = [
    (230, 25, 75),    # red
    (40, 160, 60),    # green
    (0, 130, 200),    # blue
    (240, 120, 30),   # orange
    (145, 30, 180),   # purple
    (0, 150, 150),    # teal
    (230, 50, 200),   # magenta
    (140, 90, 40),    # brown
]
TEXT_COLOR: RGB = (255, 255, 255)


def _load_font(size: int) -> ImageFont.ImageFont:
    """Pillow's built-in font at the given size, with a fixed-size fallback."""
    try:
        return ImageFont.load_default(size=size)
    except Exception:  # very old Pillow, or no scalable-font support
        return ImageFont.load_default()


def draw_detections(
    image: Image.Image,
    detections: Iterable[Detection],
    scale: float = 1.0,
    line_width: Optional[int] = None,
    font_size: Optional[int] = None,
) -> Image.Image:
    """Return a new RGB image with boxes and labels drawn on it.

    image: source image (not modified).
    detections: boxes in original-image pixels.
    scale: display enlargement factor (> 0). Output size is round(size * scale).
    line_width: outline width in pixels; default scales with the output size.
    font_size: label font size; default scales with the output size.
    """
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"scale must be a positive, finite number, got {scale}")
    if line_width is not None and line_width < 1:
        raise ValueError(f"line_width must be at least 1, got {line_width}")
    if font_size is not None and font_size < 1:
        raise ValueError(f"font_size must be at least 1, got {font_size}")

    src_w, src_h = image.size
    out_w = max(1, round(src_w * scale))
    out_h = max(1, round(src_h * scale))
    # Use the factors actually applied to the pixel grid, so boxes align exactly
    # even when rounding makes the horizontal and vertical factors differ slightly.
    scale_x = out_w / src_w
    scale_y = out_h / src_h

    longest = max(out_w, out_h)
    if line_width is None:
        line_width = max(2, round(longest / 300))
    if font_size is None:
        font_size = max(12, round(longest / 50))

    canvas = image.convert("RGB").resize((out_w, out_h), Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(canvas)
    font = _load_font(font_size)
    pad = max(2, font_size // 4)

    for det in detections:
        color = PALETTE[det.label_id % len(PALETTE)]
        x1, y1, x2, y2 = scale_box(det.box, scale_x, scale_y)
        left, right = sorted((round(x1), round(x2)))
        top, bottom = sorted((round(y1), round(y2)))
        draw.rectangle([left, top, right, bottom], outline=color, width=line_width)

        # Label strip: above the box if there is room, otherwise inside its top
        # edge; shifted left if it would run off the right side of the image.
        text = f"{det.label} {det.score:.2f}"
        tb = draw.textbbox((0, 0), text, font=font)
        label_w = (tb[2] - tb[0]) + 2 * pad
        label_h = (tb[3] - tb[1]) + 2 * pad
        label_x = max(0, min(left, out_w - label_w))
        label_y = top - label_h
        if label_y < 0:
            label_y = top
        draw.rectangle(
            [label_x, label_y, label_x + label_w - 1, label_y + label_h - 1], fill=color
        )
        draw.text(
            (label_x + pad - tb[0], label_y + pad - tb[1]), text, font=font, fill=TEXT_COLOR
        )

    return canvas