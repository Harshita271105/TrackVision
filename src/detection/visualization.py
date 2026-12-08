"""Visualization helpers for production object detections."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .schemas import Detection


def draw_detections(
    image: Image.Image,
    detections: Iterable[Detection],
    *,
    line_width: int = 3,
    show_score: bool = True,
) -> Image.Image:
    """Return an annotated RGB copy of *image* without modifying the source.

    Bounding boxes use the source image's pixel coordinate system:
    (x1, y1, x2, y2). Coordinates are clamped to the image boundaries.
    """
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL.Image.Image")
    if isinstance(line_width, bool) or not isinstance(line_width, int) or line_width < 1:
        raise ValueError("line_width must be a positive integer")

    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()

    # Stable class colors keep repeated runs visually consistent.
    colors = {
        "person": (40, 170, 255),
        "motorbike": (255, 145, 35),
    }
    fallback_color = (60, 220, 120)
    width, height = annotated.size

    for detection in detections:
        x1, y1, x2, y2 = detection.box
        x1 = max(0, min(width - 1, int(round(x1))))
        y1 = max(0, min(height - 1, int(round(y1))))
        x2 = max(0, min(width - 1, int(round(x2))))
        y2 = max(0, min(height - 1, int(round(y2))))

        if x2 <= x1 or y2 <= y1:
            continue

        color = colors.get(detection.label.lower(), fallback_color)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)

        label = detection.label
        if show_score:
            label = f"{label} {detection.score:.2f}"

        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        text_width = right - left
        text_height = bottom - top
        text_x = x1
        text_y = max(0, y1 - text_height - 6)

        # Keep the label background inside the image.
        bg_right = min(width - 1, text_x + text_width + 6)
        bg_bottom = min(height - 1, text_y + text_height + 4)
        draw.rectangle(
            (text_x, text_y, bg_right, bg_bottom),
            fill=color,
        )
        draw.text(
            (text_x + 3, text_y + 1),
            label,
            fill=(0, 0, 0),
            font=font,
        )

    return annotated


def save_annotated_image(
    image: Image.Image,
    detections: Iterable[Detection],
    output_path: str | Path,
    *,
    line_width: int = 3,
    show_score: bool = True,
) -> Path:
    """Draw detections and save the result as an image.

    Parent directories are created when needed. The original image is not
    modified. The returned path is the resolved output path.
    """
    path = Path(output_path)
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise ValueError("output_path must use .jpg, .jpeg, .png, or .webp")

    path.parent.mkdir(parents=True, exist_ok=True)
    annotated = draw_detections(
        image,
        detections,
        line_width=line_width,
        show_score=show_score,
    )
    try:
        save_format = "JPEG" if path.suffix.lower() in {".jpg", ".jpeg"} else None
        if save_format == "JPEG":
            annotated.save(path, format=save_format, quality=95)
        else:
            annotated.save(path)
    finally:
        annotated.close()

    return path.resolve()
