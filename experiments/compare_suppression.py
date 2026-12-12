"""Compare motorbike duplicate-suppression thresholds."""

from pathlib import Path

from src.detection.manifest import read_manifest
from src.detection.suppression import suppress_duplicate_detections


MANIFEST = Path("output/batch_test/detections.jsonl")

CONFIGURATIONS = [
    ("Strict IoS", 0.95, 0.99),
    ("Medium IoS", 0.95, 0.98),
    ("Current", 0.95, 0.95),
]

def main():
    snapshot = read_manifest(MANIFEST)

    records = [
        record
        for record in snapshot.records
        if record.status == "ok"
    ]

    print(f"Images evaluated: {len(records)}")

    total_original = 0

    for name, iou, ios in CONFIGURATIONS:
        total_motorbikes = 0
        total_kept = 0
        total_suppressed = 0

        print("\n" + "=" * 65)
        print(f"{name}: IoU={iou:.2f}, IoS={ios:.2f}")
        print("=" * 65)

        for record in records:
            motorbikes = tuple(
                detection
                for detection in record.detections
                if detection.label.lower() == "motorbike"
            )

            result = suppress_duplicate_detections(
                motorbikes,
                target_labels=("motorbike",),
                iou_threshold=iou,
                ios_threshold=ios,
            )

            original_count = len(motorbikes)
            kept_count = len(result.kept_detections)
            suppressed_count = result.suppressed_count

            total_motorbikes += original_count
            total_kept += kept_count
            total_suppressed += suppressed_count

            if suppressed_count:
                filename = Path(record.source_path).name
                print(
                    f"\n{filename}: "
                    f"{original_count} original, "
                    f"{kept_count} kept, "
                    f"{suppressed_count} suppressed"
                )

                for item in result.suppressed:
                    print(
                        f"  Detection #{item.detection_index} "
                        f"-> kept #{item.kept_detection_index} | "
                        f"IoU={item.overlap.iou:.3f}, "
                        f"IoS={item.overlap.ios:.3f}"
                    )

        if name == "Baseline":
            total_original = total_motorbikes

        print("\nSummary")
        print(f"Original motorbike detections: {total_motorbikes}")
        print(f"Retained detections:           {total_kept}")
        print(f"Suppressed detections:         {total_suppressed}")

    print("\n" + "=" * 65)
    print(f"Baseline original detections: {total_original}")
    print("=" * 65)


if __name__ == "__main__":
    main()