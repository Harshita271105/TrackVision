"""Tests for rider-to-bike association and multi-region sub-crop derivation."""

import unittest

from PIL import Image

from src.association import (
    AssociationConfig,
    associate_bikes_and_riders,
    compute_rider_bike_compatibility,
    crop_box_from_image,
)
from src.detection.schemas import Detection, ImageDetectionRecord


def _make_record(detections, width=640, height=480, status="ok", error=None):
    return ImageDetectionRecord(
        image_id="a" * 64,
        source_path="track/img_01.jpg",
        model_id="test-model",
        confidence_threshold=0.3,
        detections=tuple(detections),
        image_width=width if status == "ok" else None,
        image_height=height if status == "ok" else None,
        exif_orientation=1 if status == "ok" else None,
        status=status,
        error=error,
    )


class AssociationTests(unittest.TestCase):
    def test_pairs_rider_with_bike_and_ignores_distant_spectators(self):
        # Foreground bike + rider + 2 distant grandstand spectators at top of frame
        dets = [
            Detection(3, "motorbike", 0.90, (120, 150, 420, 390)),
            Detection(0, "person", 0.85, (180, 70, 350, 320)),
            Detection(0, "person", 0.70, (20, 5, 45, 45)),
            Detection(0, "person", 0.65, (550, 10, 575, 50)),
        ]
        entities = associate_bikes_and_riders(_make_record(dets))
        self.assertEqual(len(entities), 1)
        ent = entities[0]
        self.assertEqual(ent.bike_detection_index, 0)
        self.assertEqual(ent.rider_detection_index, 1)
        self.assertIsNotNone(ent.helmet_box)
        self.assertIsNotNone(ent.suit_box)
        self.assertGreater(ent.association_score, 0.25)

    def test_multi_bike_one_to_one_assignment(self):
        dets = [
            Detection(3, "motorbike", 0.91, (40, 160, 260, 360)),
            Detection(0, "person", 0.88, (80, 80, 220, 300)),
            Detection(3, "motorbike", 0.87, (360, 170, 580, 380)),
            Detection(0, "person", 0.84, (400, 90, 540, 310)),
        ]
        entities = associate_bikes_and_riders(_make_record(dets))
        self.assertEqual(len(entities), 2)
        self.assertEqual(entities[0].rider_detection_index, 1)
        self.assertEqual(entities[1].rider_detection_index, 3)

    def test_rejects_paddock_or_crowd_image_without_motorbikes(self):
        dets = [
            Detection(0, "person", 0.92, (100, 50, 220, 400)),
            Detection(0, "person", 0.88, (260, 60, 380, 410)),
        ]
        entities = associate_bikes_and_riders(_make_record(dets))
        self.assertEqual(entities, ())

    def test_suppresses_duplicate_motorbike_detections(self):
        dets = [
            Detection(3, "motorbike", 0.92, (100, 150, 400, 380)),
            Detection(3, "motorbike", 0.55, (104, 152, 398, 378)),
        ]
        entities = associate_bikes_and_riders(
            _make_record(dets),
            config=AssociationConfig(bike_suppression_iou=0.85),
        )
        self.assertEqual(len(entities), 1)
        self.assertAlmostEqual(entities[0].bike_score, 0.92)

    def test_subcrops_crop_safely_within_image_bounds(self):
        dets = [
            Detection(3, "motorbike", 0.90, (-5, 100, 250, 400)),
            Detection(0, "person", 0.82, (40, 10, 200, 320)),
        ]
        entities = associate_bikes_and_riders(_make_record(dets, width=300, height=350))
        self.assertEqual(len(entities), 1)
        ent = entities[0]
        with Image.new("RGB", (300, 350), (200, 30, 30)) as img:
            for box in (ent.full_box, ent.livery_box, ent.helmet_box, ent.suit_box):
                crop = crop_box_from_image(img, box)
                self.assertIsNotNone(crop)
                crop.close()

    def test_rider_compatibility_rejects_distant_person(self):
        self.assertEqual(
            compute_rider_bike_compatibility((200, 200, 400, 380), (10, 10, 40, 60)),
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
