"""Tests for ReviewSession persistence, corrections, undo/redo, and export outputs."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.association import BikeEntity
from src.clustering.scalable_clustering import (
    EntityAssignment,
    ScalableBikeCluster,
    ScalableClusteringResult,
)
from src.detection.schemas import ImageDetectionRecord
from src.export import export_outputs
from src.ocr.enhanced import EntityOCRResult
from src.review import ReviewSession


def _make_sample_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with Image.new("RGB", (240, 160), color) as img:
        img.save(path, format="JPEG")


class ReviewAndExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.input_dir = self.root / "photos"
        self.job_dir = self.root / "job"

        _make_sample_image(self.input_dir / "a/p1.jpg", (200, 30, 30))
        _make_sample_image(self.input_dir / "a/p2.jpg", (200, 40, 40))
        _make_sample_image(self.input_dir / "b/p3.jpg", (30, 60, 220))
        _make_sample_image(self.input_dir / "multi.jpg", (120, 120, 120))
        _make_sample_image(self.input_dir / "crowd.jpg", (80, 80, 80))

        self.det_records = [
            ImageDetectionRecord("1" * 64, "a/p1.jpg", "m", 0.3, (), 240, 160, 1, "ok"),
            ImageDetectionRecord("2" * 64, "a/p2.jpg", "m", 0.3, (), 240, 160, 1, "ok"),
            ImageDetectionRecord("3" * 64, "b/p3.jpg", "m", 0.3, (), 240, 160, 1, "ok"),
            ImageDetectionRecord("4" * 64, "multi.jpg", "m", 0.3, (), 240, 160, 1, "ok"),
            ImageDetectionRecord("5" * 64, "crowd.jpg", "m", 0.3, (), 240, 160, 1, "ok"),
        ]
        self.entities = [
            BikeEntity("e1", "1" * 64, "a/p1.jpg", 0, 0, None, (10, 10, 100, 100), None, (10, 10, 100, 100), (15, 15, 95, 90), None, None, (), 0.9, None, 0.0),
            BikeEntity("e2", "2" * 64, "a/p2.jpg", 0, 0, None, (10, 10, 100, 100), None, (10, 10, 100, 100), (15, 15, 95, 90), None, None, (), 0.88, None, 0.0),
            BikeEntity("e3", "3" * 64, "b/p3.jpg", 0, 0, None, (10, 10, 100, 100), None, (10, 10, 100, 100), (15, 15, 95, 90), None, None, (), 0.85, None, 0.0),
            BikeEntity("e4", "4" * 64, "multi.jpg", 0, 0, None, (10, 10, 100, 100), None, (10, 10, 100, 100), (15, 15, 95, 90), None, None, (), 0.84, None, 0.0),
            BikeEntity("e5", "4" * 64, "multi.jpg", 1, 1, None, (120, 10, 220, 100), None, (120, 10, 220, 100), (125, 15, 215, 90), None, None, (), 0.82, None, 0.0),
        ]
        self.ocr = {
            "e1": EntityOCRResult("e1", "1" * 64, "46", 0.90, (), 1),
            "e2": EntityOCRResult("e2", "2" * 64, "46", 0.87, (), 1),
            "e3": EntityOCRResult("e3", "3" * 64, "27", 0.85, (), 1),
        }
        self.clustering = ScalableClusteringResult(
            clusters=(
                ScalableBikeCluster("Bike_001", "Bike_001_#46", "Bike 001 (#46)", "46", 0.9, ("e1", "e2", "e4"), ("1" * 64, "2" * 64, "4" * 64), 0.91),
                ScalableBikeCluster("Bike_002", "Bike_002_#27", "Bike 002 (#27)", "27", 0.85, ("e3", "e5"), ("3" * 64, "4" * 64), 0.86),
            ),
            assignments=(
                EntityAssignment("e1", "1" * 64, "a/p1.jpg", "Bike_001", "Bike_001_#46", "46", 0.9, 0.9, 0.92, "assigned", "match"),
                EntityAssignment("e2", "2" * 64, "a/p2.jpg", "Bike_001", "Bike_001_#46", "46", 0.87, 0.88, 0.90, "assigned", "match"),
                EntityAssignment("e3", "3" * 64, "b/p3.jpg", "Bike_002", "Bike_002_#27", "27", 0.85, 0.85, 0.86, "assigned", "match"),
                EntityAssignment("e4", "4" * 64, "multi.jpg", "Bike_001", "Bike_001_#46", "46", 0.0, 0.84, 0.85, "assigned", "match"),
                EntityAssignment("e5", "4" * 64, "multi.jpg", "Bike_002", "Bike_002_#27", "27", 0.0, 0.82, 0.84, "assigned", "match"),
            ),
            unsorted_entity_ids=(),
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_export_creates_folders_reports_and_contact_sheets(self):
        session = ReviewSession.build_from_pipeline(
            state_path=self.job_dir / "review_state.json",
            input_dir=self.input_dir,
            output_dir=self.job_dir,
            detection_records=self.det_records,
            entities=self.entities,
            ocr_results=self.ocr,
            clustering=self.clustering,
        )
        summary = export_outputs(session)
        out = Path(summary.export_root)

        self.assertTrue((out / "Bike_001_#46" / "p1.jpg").is_file())
        self.assertTrue((out / "Bike_001_#46" / "p2.jpg").is_file())
        self.assertTrue((out / "Bike_002_#27" / "p3.jpg").is_file())
        self.assertTrue((out / "Multiple_Bikes" / "multi.jpg").is_file())
        self.assertTrue((out / "Unsorted" / "crowd.jpg").is_file())
        self.assertTrue((out / "Contact_Sheets" / "Bike_001_#46_contact_sheet.jpg").is_file())
        self.assertTrue((out / "Reports" / "manifest.csv").is_file())
        self.assertTrue((out / "Reports" / "manifest.json").is_file())
        self.assertTrue((out / "Reports" / "summary.json").is_file())

        with (out / "Reports" / "manifest.csv").open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 5)

        # Originals remain untouched
        self.assertTrue((self.input_dir / "a/p1.jpg").is_file())

    def test_review_operations_persist_undo_and_reexport(self):
        state_path = self.job_dir / "review_state.json"
        session = ReviewSession.build_from_pipeline(
            state_path=state_path,
            input_dir=self.input_dir,
            output_dir=self.job_dir,
            detection_records=self.det_records,
            entities=self.entities,
            ocr_results=self.ocr,
            clustering=self.clustering,
        )

        # Rename Bike_001 to rider name
        session.rename_cluster("Bike_001", rider_name="Rossi")
        self.assertIn("Rossi", session.clusters["Bike_001"].folder_name)

        # Move e2 to Unsorted, then undo
        session.move_entities(["e2"], None)
        self.assertIsNone(session.entities["e2"].cluster_id)
        self.assertTrue(session.undo())
        self.assertEqual(session.entities["e2"].cluster_id, "Bike_001")

        # Split e2 into a new cluster
        new_cid = session.split_cluster("Bike_001", ["e2"], display_name="Split Bike")
        self.assertIn(new_cid, session.clusters)

        # Merge new cluster back into Bike_002
        session.merge_clusters([new_cid], "Bike_002")
        self.assertNotIn(new_cid, session.clusters)
        self.assertEqual(session.entities["e2"].cluster_id, "Bike_002")

        # Reload from disk and verify persistence
        reloaded = ReviewSession.load(state_path)
        self.assertEqual(reloaded.entities["e2"].cluster_id, "Bike_002")
        self.assertEqual(reloaded.clusters["Bike_001"].rider_name, "Rossi")
        self.assertEqual(reloaded.images["2" * 64].review_status, "manual")

        summary = export_outputs(reloaded)
        out = Path(summary.export_root)
        self.assertTrue((out / reloaded.clusters["Bike_001"].folder_name / "p1.jpg").is_file())
        self.assertTrue((out / reloaded.clusters["Bike_002"].folder_name / "p2.jpg").is_file())
        manifest = json.loads((out / "Reports" / "manifest.json").read_text(encoding="utf-8"))
        rec_p2 = next(r for r in manifest["records"] if r["original_filename"] == "p2.jpg")
        self.assertEqual(rec_p2["review_status"], "manual")


if __name__ == "__main__":
    unittest.main()
