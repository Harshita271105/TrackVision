
"""Create readable motorbike detection overlap diagnostics."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.detection.manifest import read_manifest
from src.image_loader import load_oriented_image


MANIFEST = Path("output/batch_test/detections.jsonl")
OUTPUT = Path("output/batch_test/overlap_inspection")

TARGET_IMAGES = {"race_05.jpeg", "race_07.jpeg", "race_09.jpeg"}
SCALE = 4
PANEL_WIDTH = 320

COLORS = [
    (255, 135, 35),
    (0, 145, 220),
    (190, 70, 180),
    (40, 160, 100),
    (210, 170, 20),
]


def locate_image(filename: str) -> Path:
    candidates = [
        Path(filename),
        Path("data") / filename,
        Path("data/raw") / filename,
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    matches = list(Path("data").rglob(filename))

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Could not uniquely locate original image: {filename}"
        )

    return matches[0]


def get_font(size: int):
    try:
        return ImageFont.truetype(
            r"C:\Windows\Fonts\arial.ttf", size
        )
    except OSError:
        return ImageFont.load_default()


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    snapshot = read_manifest(MANIFEST)

    for record in snapshot.records:
        filename = Path(record.source_path).name

        if filename not in TARGET_IMAGES or record.status != "ok":
            continue

        source_path = locate_image(filename)

        with load_oriented_image(source_path) as original:
            expected_size = (record.image_width, record.image_height)

            if original.size != expected_size:
                raise ValueError(
                    f"Image dimensions mismatch for {filename}: "
                    f"{original.size} != {expected_size}"
                )

            bikes = [
                (index, detection)
                for index, detection in enumerate(record.detections)
                if detection.label.lower() == "motorbike"
            ]

            if not bikes:
                print("No motorbike detections:", filename)
                continue

            enlarged = original.resize(
                (original.width * SCALE, original.height * SCALE),
                Image.Resampling.LANCZOS,
            )

            image_width, image_height = enlarged.size
            canvas = Image.new(
                "RGB",
                (image_width + PANEL_WIDTH, image_height),
                "white",
            )
            canvas.paste(enlarged, (0, 0))
            enlarged.close()

        draw = ImageDraw.Draw(canvas)
        title_font = get_font(19)
        body_font = get_font(16)

        draw.text(
            (image_width + 15, 15),
            filename,
            fill="black",
            font=title_font,
        )
        draw.text(
            (image_width + 15, 48),
            "Motorbike detections",
            fill="black",
            font=body_font,
        )

        for position, (index, detection) in enumerate(bikes):
            color = COLORS[position % len(COLORS)]

            x1, y1, x2, y2 = detection.box
            box = (
                round(x1 * SCALE),
                round(y1 * SCALE),
                round(x2 * SCALE),
                round(y2 * SCALE),
            )

            draw.rectangle(box, outline=color, width=3)

            legend_y = 85 + position * 55

            draw.rectangle(
                (image_width + 16, legend_y,
                 image_width + 38, legend_y + 17),
                fill=color,
            )
            draw.text(
                (image_width + 48, legend_y),
                f"Detection #{index}",
                fill="black",
                font=body_font,
            )
            draw.text(
                (image_width + 48, legend_y + 22),
                f"Confidence: {detection.score:.3f}",
                fill="black",
                font=body_font,
            )

        destination = OUTPUT / f"{Path(filename).stem}_clean.png"
        canvas.save(destination)
        canvas.close()

        print("Saved:", destination)


if __name__ == "__main__":
    main()
