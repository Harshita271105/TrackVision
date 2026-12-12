"""Thumbnail contact sheet generator for TrackVision bike clusters."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont

from src.image_loader import load_oriented_image


def _get_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def generate_cluster_contact_sheet(
    *,
    title: str,
    subtitle: str,
    image_items: Sequence[tuple[Path, str, str]],  # (abs_path, label, badge)
    output_path: str | Path,
    columns: int = 5,
    thumb_width: int = 240,
    thumb_height: int = 160,
    max_items: int = 60,
) -> Path | None:
    """Render a clean dark-themed JPEG contact sheet for a bike cluster.

    Opens one source image at a time and immediately resizes it so memory
    stays tiny even for large clusters.
    """
    if not image_items:
        return None

    shown = list(image_items[:max_items])
    truncated = len(image_items) - len(shown)

    cols = max(1, min(columns, len(shown)))
    rows = math.ceil(len(shown) / cols)

    pad = 16
    header_h = 68
    cell_footer_h = 38
    cell_w = thumb_width
    cell_h = thumb_height + cell_footer_h

    canvas_w = pad + cols * (cell_w + pad)
    canvas_h = header_h + pad + rows * (cell_h + pad) + (28 if truncated > 0 else 0)

    canvas = Image.new("RGB", (canvas_w, canvas_h), (20, 24, 31))
    draw = ImageDraw.Draw(canvas)
    title_font = _get_font(22)
    sub_font = _get_font(14)
    label_font = _get_font(12)

    # Header bar
    draw.rectangle((0, 0, canvas_w, header_h), fill=(29, 35, 46))
    draw.text((pad, 12), title, fill=(242, 245, 250), font=title_font)
    draw.text((pad, 42), subtitle, fill=(160, 174, 192), font=sub_font)

    for idx, (img_path, label, badge) in enumerate(shown):
        r = idx // cols
        c = idx % cols
        x = pad + c * (cell_w + pad)
        y = header_h + pad + r * (cell_h + pad)

        # Card background
        draw.rectangle(
            (x - 2, y - 2, x + cell_w + 2, y + cell_h + 2),
            fill=(30, 36, 46),
            outline=(52, 61, 76),
            width=1,
        )

        # Load and fit thumbnail safely
        try:
            with load_oriented_image(img_path) as src:
                rgb = src.convert("RGB")
                try:
                    rgb.thumbnail((cell_w, thumb_height), Image.Resampling.LANCZOS)
                    tx = x + (cell_w - rgb.width) // 2
                    ty = y + (thumb_height - rgb.height) // 2
                    canvas.paste(rgb, (tx, ty))
                finally:
                    rgb.close()
        except Exception:
            draw.rectangle((x, y, x + cell_w, y + thumb_height), fill=(45, 28, 32))
            draw.text((x + 12, y + thumb_height // 2 - 8), "Unreadable", fill=(235, 130, 130), font=sub_font)

        short_label = label if len(label) <= 28 else ("..." + label[-25:])
        draw.text((x + 4, y + thumb_height + 4), short_label, fill=(226, 232, 240), font=label_font)
        if badge:
            draw.text((x + 4, y + thumb_height + 20), badge, fill=(96, 165, 250), font=label_font)

    if truncated > 0:
        note = f"+ {truncated} additional photo(s) in this cluster not shown on this sheet."
        draw.text((pad, canvas_h - 24), note, fill=(148, 163, 184), font=sub_font)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.jpg")
    try:
        canvas.save(tmp_path, format="JPEG", quality=88)
        tmp_path.replace(out_path)
    finally:
        canvas.close()
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return out_path
