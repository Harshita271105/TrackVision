"""Headless PySide6 GUI workflow tests for TrackVisionMainWindow."""

import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtWidgets import QApplication

from src.association import BikeEntity
from src.clustering.scalable_clustering import (
    EntityAssignment,
    ScalableBikeCluster,
    ScalableClusteringResult,
)
from src.detection.schemas import ImageDetectionRecord
from src.gui.app import TrackVisionMainWindow
from src.ocr.enhanced import EntityOCRResult
from src.review import ReviewSession


class GuiWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt_app = QApplication.instance() or QApplication([])

    def test_gui_loads_job_and_executes_review_actions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "photos"
            job = root / "job"
            inp.mkdir()
            for name, col in (("a1.jpg", (200, 30, 30)), ("a2.jpg", (200, 35, 35)), ("b1.jpg", (30, 60, 210))):
                with Image.new("RGB", (180, 120), col) as im:
                    im.save(inp / name, format="JPEG")

            det_records = [
                ImageDetectionRecord("1" * 64, "a1.jpg", "m", 0.3, (), 180, 120, 1, "ok"),
                ImageDetectionRecord("2" * 64, "a2.jpg", "m", 0.3, (), 180, 120, 1, "ok"),
                ImageDetectionRecord("3" * 64, "b1.jpg", "m", 0.3, (), 180, 120, 1, "ok"),
            ]
            entities = [
                BikeEntity("e1", "1" * 64, "a1.jpg", 0, 0, None, (10, 10, 100, 100), None, (10, 10, 100, 100), (15, 15, 95, 90), None, None, (), 0.9, None, 0.0),
                BikeEntity("e2", "2" * 64, "a2.jpg", 0, 0, None, (10, 10, 100, 100), None, (10, 10, 100, 100), (15, 15, 95, 90), None, None, (), 0.88, None, 0.0),
                BikeEntity("e3", "3" * 64, "b1.jpg", 0, 0, None, (10, 10, 100, 100), None, (10, 10, 100, 100), (15, 15, 95, 90), None, None, (), 0.86, None, 0.0),
            ]
            ocr = {
                "e1": EntityOCRResult("e1", "1" * 64, "46", 0.9, (), 1),
                "e2": EntityOCRResult("e2", "2" * 64, "46", 0.88, (), 1),
                "e3": EntityOCRResult("e3", "3" * 64, "27", 0.85, (), 1),
            }
            clustering = ScalableClusteringResult(
                clusters=(
                    ScalableBikeCluster("Bike_001", "Bike_001_#46", "Bike 001 (#46)", "46", 0.9, ("e1", "e2"), ("1" * 64, "2" * 64), 0.9),
                    ScalableBikeCluster("Bike_002", "Bike_002_#27", "Bike 002 (#27)", "27", 0.85, ("e3",), ("3" * 64,), 0.86),
                ),
                assignments=(
                    EntityAssignment("e1", "1" * 64, "a1.jpg", "Bike_001", "Bike_001_#46", "46", 0.9, 0.9, 0.91, "assigned", "match"),
                    EntityAssignment("e2", "2" * 64, "a2.jpg", "Bike_001", "Bike_001_#46", "46", 0.88, 0.88, 0.89, "assigned", "match"),
                    EntityAssignment("e3", "3" * 64, "b1.jpg", "Bike_002", "Bike_002_#27", "27", 0.85, 0.86, 0.86, "assigned", "match"),
                ),
                unsorted_entity_ids=(),
            )
            ReviewSession.build_from_pipeline(
                state_path=job / "review_state.json",
                input_dir=inp,
                output_dir=job,
                detection_records=det_records,
                entities=entities,
                ocr_results=ocr,
                clustering=clustering,
            )

            win = TrackVisionMainWindow(initial_job_dir=job)
            try:
                self.assertEqual(win.kpi_total_images.text(), "3")
                self.assertEqual(win.kpi_bike_clusters.text(), "2")
                self.assertGreaterEqual(win.cluster_list.count(), 4)
                self.assertEqual(win.manifest_table.rowCount(), 3)

                # Select Bike_001, select first thumbnail, move to Unsorted, then undo
                win.cluster_list.setCurrentRow(0)
                self.assertEqual(win.thumb_list.count(), 2)
                win.thumb_list.item(0).setSelected(True)
                win._move_selected_to_unsorted()
                self.assertEqual(win.kpi_unsorted.text(), "1")
                self.assertTrue(win.btn_undo.isEnabled())
                win._undo_review()
                self.assertEqual(win.kpi_unsorted.text(), "0")
            finally:
                win.close()


if __name__ == "__main__":
    unittest.main()
