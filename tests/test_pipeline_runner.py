import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

from src.pipeline.runner import run_pipeline
from src.ocr.manifest import OCRManifestConfig


class TestPipelineRunner(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        self.input_dir = self.root / "input"
        self.output_dir = self.root / "output"

        self.input_dir.mkdir()

        self.detector = MagicMock()
        self.recognizer = MagicMock()
        self.embedder = MagicMock()

        self.ocr_config = OCRManifestConfig(
            engine_id="easyocr-test",
            languages=("en",),
            min_confidence=0.20,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    @patch("src.pipeline.runner.run_embedding_batch")
    @patch("src.pipeline.runner.EmbeddingStore")
    @patch("src.pipeline.runner.run_ocr_batch")
    @patch("src.pipeline.runner.run_batch")
    def test_pipeline_completes_all_stages(
        self,
        mock_detection,
        mock_ocr,
        mock_store_class,
        mock_embedding,
    ):
        mock_detection.return_value = {
            "processed_successfully": 5,
            "failed": 0,
            "crops_saved": 8,
        }

        mock_ocr.return_value = {
            "processed_successfully": 8,
            "failed": 0,
            "candidates_found": 3,
        }

        mock_embedding.return_value = {
            "processed": 8,
            "failed": 0,
        }

        mock_store = mock_store_class.return_value

        result = run_pipeline(
            input_dir=self.input_dir,
            output_dir=self.output_dir,
            detector=self.detector,
            recognizer=self.recognizer,
            embedder=self.embedder,
            ocr_config=self.ocr_config,
        )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(
            result["detection"]["processed_successfully"], 5
        )
        self.assertEqual(
            result["ocr"]["candidates_found"], 3
        )

        mock_detection.assert_called_once()
        mock_ocr.assert_called_once()
        mock_store.initialize.assert_called_once()
        mock_embedding.assert_called_once()

        state_path = self.output_dir / "job_state.json"

        self.assertTrue(state_path.exists())

        with state_path.open("r", encoding="utf-8") as file:
            state = json.load(file)

        self.assertEqual(state["status"], "completed")
        self.assertEqual(
            state["stages"]["detection"]["status"], "completed"
        )
        self.assertEqual(
            state["stages"]["ocr"]["status"], "completed"
        )
        self.assertEqual(
            state["stages"]["embeddings"]["status"], "completed"
        )

    @patch("src.pipeline.runner.run_embedding_batch")
    @patch("src.pipeline.runner.EmbeddingStore")
    @patch("src.pipeline.runner.run_ocr_batch")
    @patch("src.pipeline.runner.run_batch")
    def test_pipeline_stops_if_detection_fails(
        self,
        mock_detection,
        mock_ocr,
        mock_store_class,
        mock_embedding,
    ):
        mock_detection.side_effect = RuntimeError(
            "Detection model failed"
        )

        with self.assertRaisesRegex(
            RuntimeError, "Detection model failed"
        ):
            run_pipeline(
                input_dir=self.input_dir,
                output_dir=self.output_dir,
                detector=self.detector,
                recognizer=self.recognizer,
                embedder=self.embedder,
                ocr_config=self.ocr_config,
            )

        mock_ocr.assert_not_called()
        mock_store_class.assert_not_called()
        mock_embedding.assert_not_called()

        state_path = self.output_dir / "job_state.json"

        with state_path.open("r", encoding="utf-8") as file:
            state = json.load(file)

        self.assertEqual(state["status"], "failed")
        self.assertIn("Detection model failed", state["error"])
        self.assertEqual(
            state["stages"]["detection"]["status"], "running"
        )

    def test_pipeline_rejects_missing_input_directory(self):
        missing_dir = self.root / "missing"

        with self.assertRaises(NotADirectoryError):
            run_pipeline(
                input_dir=missing_dir,
                output_dir=self.output_dir,
                detector=self.detector,
                recognizer=self.recognizer,
                embedder=self.embedder,
                ocr_config=self.ocr_config,
            )


if __name__ == "__main__":
    unittest.main()