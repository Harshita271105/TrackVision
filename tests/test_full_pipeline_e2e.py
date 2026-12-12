"""End-to-end integration tests for run_full_job including resume and edge cases."""

import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import PipelineConfig
from src.detection.schemas import Detection
from src.ocr.schemas import OCRTextRegion
from src.pipeline.runner import JobCancelledError, run_full_job
from src.review import ReviewSession


class SyntheticDetector:
    model_id = "fake-rtdetr"
    confidence_threshold = 0.3

    def __init__(self, cancel_after: int | None = None, cancel_event: threading.Event | None = None):
        self.calls = 0
        self.cancel_after = cancel_after
        self.cancel_event = cancel_event

    def detect(self, image: Image.Image):
        self.calls += 1
        if self.cancel_after is not None and self.calls >= self.cancel_after and self.cancel_event is not None:
            self.cancel_event.set()
        arr = np.asarray(image)
        mean_r, mean_g, mean_b = arr.mean(axis=(0, 1))
        # Grayscale paddock/crowd image -> only persons, no motorbike
        if abs(mean_r - mean_g) < 5 and abs(mean_g - mean_b) < 5:
            return (Detection(0, "person", 0.85, (40, 20, 120, 180)),)
        # Multi-bike purple image -> two bikes
        if mean_r > 150 and mean_b > 150:
            return (
                Detection(3, "motorbike", 0.90, (10, 60, 110, 170)),
                Detection(0, "person", 0.85, (25, 15, 95, 135)),
                Detection(3, "motorbike", 0.88, (130, 60, 230, 170)),
                Detection(0, "person", 0.82, (145, 15, 215, 135)),
            )
        # Single bike + rider
        return (
            Detection(3, "motorbike", 0.92, (40, 60, 200, 170)),
            Detection(0, "person", 0.88, (70, 15, 170, 140)),
        )


class SyntheticOCR:
    def read_text(self, image: Image.Image):
        arr = np.asarray(image)
        mean_r, _, mean_b = arr.mean(axis=(0, 1))
        box = ((0, 0), (20, 0), (20, 20), (0, 20))
        if mean_r > 170 and mean_b < 80:
            return (OCRTextRegion("46", 0.91, box),)
        if mean_b > 170 and mean_r < 80:
            return (OCRTextRegion("27", 0.89, box),)
        return ()


class SyntheticEmbedder:
    model_id = "fake-dinov2"

    def embed_batch(self, images, batch_size=16):
        vecs = []
        for img in images:
            arr = np.asarray(img, dtype=np.float32)
            v = np.zeros(384, dtype=np.float32)
            v[:3] = arr.mean(axis=(0, 1)) + 1.0
            v /= np.linalg.norm(v)
            vecs.append(v)
        return np.vstack(vecs).astype(np.float32)


def _save_solid(path: Path, rgb: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with Image.new("RGB", (240, 180), rgb) as img:
        img.save(path, format="JPEG")


class FullPipelineE2ETests(unittest.TestCase):
    def test_end_to_end_job_handles_edge_cases_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "input"
            out = root / "job"

            _save_solid(inp / "day1/red_1.jpg", (210, 30, 30))
            _save_solid(inp / "day1/red_2.jpg", (210, 32, 32))
            _save_solid(inp / "day2/blue_1.jpg", (30, 40, 215))
            _save_solid(inp / "day2/blue_2.jpg", (32, 42, 215))
            _save_solid(inp / "multi.jpg", (190, 40, 190))
            _save_solid(inp / "paddock.jpg", (120, 120, 120))
            (inp / "corrupt.jpg").write_bytes(b"not a real jpeg")

            cfg = PipelineConfig(detection_batch_size=1, embedding_batch_size=4)

            # 1. Simulate interruption mid-detection
            cancel_evt = threading.Event()
            det_interrupt = SyntheticDetector(cancel_after=2, cancel_event=cancel_evt)
            with self.assertRaises(JobCancelledError):
                run_full_job(
                    input_dir=inp,
                    output_dir=out,
                    config=cfg,
                    detector=det_interrupt,
                    ocr_adapter=SyntheticOCR(),
                    embedder=SyntheticEmbedder(),
                    cancel_event=cancel_evt,
                )

            # 2. Resume without repeating already-detected images
            det_resume = SyntheticDetector()
            result = run_full_job(
                input_dir=inp,
                output_dir=out,
                config=cfg,
                detector=det_resume,
                ocr_adapter=SyntheticOCR(),
                embedder=SyntheticEmbedder(),
            )

            self.assertEqual(result["status"], "completed")
            # 6 valid images total, 2 already completed before cancel -> 4 remaining
            self.assertEqual(det_resume.calls, 4)

            export_root = Path(result["export"]["export_root"])
            self.assertTrue((export_root / "Reports" / "manifest.csv").is_file())
            self.assertTrue((export_root / "Reports" / "manifest.json").is_file())
            self.assertTrue((export_root / "Unsorted" / "paddock.jpg").is_file())
            self.assertGreaterEqual(result["clustering"]["cluster_count"], 2)

            # 3. Make a manual edit, re-run resume, verify manual edit preserved!
            session = ReviewSession.load(result["review_state_path"])
            first_cid = next(iter(session.clusters))
            session.rename_cluster(first_cid, rider_name="ManualRider")

            result2 = run_full_job(
                input_dir=inp,
                output_dir=out,
                config=cfg,
                detector=SyntheticDetector(),
                ocr_adapter=SyntheticOCR(),
                embedder=SyntheticEmbedder(),
            )
            session2 = ReviewSession.load(result2["review_state_path"])
            self.assertEqual(session2.clusters[first_cid].rider_name, "ManualRider")


if __name__ == "__main__":
    unittest.main()
