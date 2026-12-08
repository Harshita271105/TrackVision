from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.detection.image_ids import image_id_from_relative_path
from src.detection.manifest import (
    MANIFEST_SCHEMA_VERSION,
    DetectionManifest,
    ImageAlreadyCompletedError,
    ManifestConfig,
    ManifestConfigMismatchError,
    ManifestFormatError,
    read_manifest,
)
from src.detection.schemas import Detection, ImageDetectionRecord


class ManifestConfigTests(unittest.TestCase):
    def test_to_dict_and_from_dict_round_trip(self):
        original = ManifestConfig("detector-A", 0.3, {"input_size": [640, 640]})
        self.assertEqual(ManifestConfig.from_dict(original.to_dict()), original)

    def test_fingerprint_is_stable_for_mapping_key_order(self):
        a = ManifestConfig("detector-A", 0.3, {"a": 1, "b": {"x": True}})
        b = ManifestConfig("detector-A", 0.3, {"b": {"x": True}, "a": 1})
        self.assertEqual(a.fingerprint, b.fingerprint)

    def test_fingerprint_changes_when_configuration_changes(self):
        a = ManifestConfig("detector-A", 0.3)
        b = ManifestConfig("detector-A", 0.4)
        self.assertNotEqual(a.fingerprint, b.fingerprint)

    def test_settings_are_deeply_immutable(self):
        config = ManifestConfig("detector-A", 0.3, {"nested": {"items": [1, 2]}})
        with self.assertRaises(TypeError):
            config.settings["new"] = 1
        with self.assertRaises(TypeError):
            config.settings["nested"]["new"] = 2
        with self.assertRaises(AttributeError):
            config.settings["nested"]["items"].append(3)

    def test_rejects_blank_model_id(self):
        with self.assertRaises(ValueError):
            ManifestConfig("  ", 0.3)

    def test_rejects_threshold_out_of_range(self):
        for value in (-0.01, 1.01):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ManifestConfig("detector-A", value)

    def test_rejects_non_finite_threshold(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ManifestConfig("detector-A", value)

    def test_rejects_boolean_threshold(self):
        with self.assertRaises(TypeError):
            ManifestConfig("detector-A", True)

    def test_rejects_non_mapping_settings(self):
        with self.assertRaises(TypeError):
            ManifestConfig("detector-A", 0.3, [1, 2])

    def test_rejects_non_string_setting_keys(self):
        with self.assertRaises(TypeError):
            ManifestConfig("detector-A", 0.3, {1: "bad"})

    def test_rejects_non_json_setting_values(self):
        with self.assertRaises(TypeError):
            ManifestConfig("detector-A", 0.3, {"bad": object()})

    def test_rejects_non_finite_nested_setting(self):
        with self.assertRaises(ValueError):
            ManifestConfig("detector-A", 0.3, {"bad": float("nan")})

    def test_from_dict_rejects_missing_or_extra_fields(self):
        with self.assertRaises(ManifestFormatError):
            ManifestConfig.from_dict({"model_id": "x", "confidence_threshold": 0.3})
        with self.assertRaises(ManifestFormatError):
            ManifestConfig.from_dict({"model_id": "x", "confidence_threshold": 0.3,
                                      "settings": {}, "extra": 1})


class DetectionManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.path = self.root / "runs" / "detector.jsonl"
        self.config = ManifestConfig(
            "PekingU/rtdetr_r18vd", 0.3, {"processor_size": [640, 640]}
        )

    def tearDown(self):
        self.temp.cleanup()

    def make_record(self, relative="race/a.jpg", status="ok", error=None):
        return ImageDetectionRecord(
            image_id=image_id_from_relative_path(relative),
            source_path=relative,
            model_id=self.config.model_id,
            confidence_threshold=self.config.confidence_threshold,
            detections=(Detection(3, "motorbike", 0.91, (1, 2, 30, 40)),) if status == "ok" else (),
            image_width=120 if status == "ok" else None,
            image_height=80 if status == "ok" else None,
            exif_orientation=1,
            status=status,
            error=error,
        )

    def test_new_manifest_creates_parent_and_versioned_header(self):
        manifest = DetectionManifest(self.path, self.config)
        self.assertTrue(self.path.exists())
        header = json.loads(self.path.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(header["schema_version"], MANIFEST_SCHEMA_VERSION)
        self.assertEqual(header["config"], self.config.to_dict())
        self.assertEqual(manifest.records, ())

    def test_existing_manifest_reopens_with_same_config(self):
        DetectionManifest(self.path, self.config)
        reopened = DetectionManifest(self.path, self.config, create=False)
        self.assertEqual(reopened.config, self.config)

    def test_missing_manifest_with_create_false_raises(self):
        with self.assertRaises(FileNotFoundError):
            DetectionManifest(self.path, self.config, create=False)

    def test_empty_existing_manifest_is_rejected(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(b"")
        with self.assertRaises(ManifestFormatError):
            DetectionManifest(self.path, self.config)

    def test_append_and_read_round_trip(self):
        manifest = DetectionManifest(self.path, self.config)
        record = self.make_record()
        manifest.append(record)
        result = read_manifest(self.path)
        self.assertEqual(result.config, self.config)
        self.assertEqual(result.records, (record,))

    def test_record_line_is_jsonl_after_header(self):
        manifest = DetectionManifest(self.path, self.config)
        manifest.append(self.make_record())
        lines = self.path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(json.loads(lines[1])["source_path"], "race/a.jpg")

    def test_flushes_each_append(self):
        manifest = DetectionManifest(self.path, self.config)
        manifest.append(self.make_record())
        self.assertTrue(self.path.read_bytes().endswith(b"\n"))

    def test_rejects_expected_configuration_mismatch_on_read(self):
        DetectionManifest(self.path, self.config)
        other = ManifestConfig("different-model", 0.3)
        with self.assertRaises(ManifestConfigMismatchError):
            read_manifest(self.path, expected_config=other)

    def test_rejects_configuration_mismatch_on_reopen(self):
        DetectionManifest(self.path, self.config)
        other = ManifestConfig(self.config.model_id, 0.5)
        with self.assertRaises(ManifestConfigMismatchError):
            DetectionManifest(self.path, other)

    def test_different_settings_are_a_different_configuration(self):
        DetectionManifest(self.path, self.config)
        other = ManifestConfig(self.config.model_id, 0.3, {"processor_size": [320, 320]})
        with self.assertRaises(ManifestConfigMismatchError):
            DetectionManifest(self.path, other)

    def test_rejects_appended_record_with_wrong_model(self):
        manifest = DetectionManifest(self.path, self.config)
        record = ImageDetectionRecord(
            image_id=image_id_from_relative_path("race/a.jpg"),
            source_path="race/a.jpg", model_id="other", confidence_threshold=0.3,
            image_width=120, image_height=80,
        )
        with self.assertRaises(ManifestConfigMismatchError):
            manifest.append(record)

    def test_rejects_appended_record_with_wrong_threshold(self):
        manifest = DetectionManifest(self.path, self.config)
        record = ImageDetectionRecord(
            image_id=image_id_from_relative_path("race/a.jpg"),
            source_path="race/a.jpg", model_id=self.config.model_id,
            confidence_threshold=0.6, image_width=120, image_height=80,
        )
        with self.assertRaises(ManifestConfigMismatchError):
            manifest.append(record)

    def test_rejects_record_with_id_not_matching_source_path(self):
        manifest = DetectionManifest(self.path, self.config)
        record = ImageDetectionRecord(
            image_id="0" * 64, source_path="race/a.jpg", model_id=self.config.model_id,
            confidence_threshold=0.3, image_width=120, image_height=80,
        )
        with self.assertRaises(ManifestFormatError):
            manifest.append(record)

    def test_successful_record_marks_image_complete(self):
        manifest = DetectionManifest(self.path, self.config)
        record = self.make_record()
        manifest.append(record)
        self.assertFalse(manifest.should_process(record.image_id))
        self.assertIn(record.image_id, manifest.completed_image_ids)

    def test_unseen_image_should_be_processed(self):
        manifest = DetectionManifest(self.path, self.config)
        image_id = image_id_from_relative_path("race/new.jpg")
        self.assertTrue(manifest.should_process(image_id))

    def test_failed_record_is_retryable(self):
        manifest = DetectionManifest(self.path, self.config)
        record = self.make_record("race/bad.jpg", status="error", error="decode failed")
        manifest.append(record)
        self.assertTrue(manifest.should_process(record.image_id))
        self.assertIn(record.image_id, manifest.retryable_image_ids)

    def test_retry_success_supersedes_previous_error(self):
        manifest = DetectionManifest(self.path, self.config)
        failed = self.make_record("race/a.jpg", status="error", error="temporary")
        succeeded = self.make_record("race/a.jpg")
        manifest.append(failed)
        manifest.append(succeeded)
        self.assertEqual(len(manifest.records), 2)
        self.assertFalse(manifest.should_process(failed.image_id))
        self.assertIn(failed.image_id, manifest.completed_image_ids)
        self.assertNotIn(failed.image_id, manifest.retryable_image_ids)

    def test_successful_record_cannot_be_appended_again_by_default(self):
        manifest = DetectionManifest(self.path, self.config)
        record = self.make_record()
        manifest.append(record)
        with self.assertRaises(ImageAlreadyCompletedError):
            manifest.append(record)

    def test_explicit_successful_reprocess_can_be_appended(self):
        manifest = DetectionManifest(self.path, self.config)
        record = self.make_record()
        manifest.append(record)
        manifest.append(record, allow_successful_reprocess=True)
        self.assertEqual(len(manifest.records), 2)

    def test_latest_record_wins_when_reading_history(self):
        manifest = DetectionManifest(self.path, self.config)
        failed = self.make_record("race/a.jpg", status="error", error="temporary")
        succeeded = self.make_record("race/a.jpg")
        manifest.append(failed)
        manifest.append(succeeded)
        reopened = DetectionManifest(self.path, self.config)
        self.assertEqual(reopened.get_latest_record(failed.image_id), succeeded)
        self.assertFalse(reopened.should_process(failed.image_id))

    def test_multiple_images_have_independent_resume_state(self):
        manifest = DetectionManifest(self.path, self.config)
        good = self.make_record("race/good.jpg")
        bad = self.make_record("race/bad.jpg", status="error", error="broken")
        manifest.append(good)
        manifest.append(bad)
        self.assertFalse(manifest.should_process(good.image_id))
        self.assertTrue(manifest.should_process(bad.image_id))

    def test_truncated_final_line_is_ignored_by_reader(self):
        manifest = DetectionManifest(self.path, self.config)
        manifest.append(self.make_record())
        with self.path.open("ab") as handle:
            handle.write(b'{"image_id":"partial"')
        result = read_manifest(self.path)
        self.assertEqual(len(result.records), 1)
        self.assertTrue(result.ignored_truncated_tail)

    def test_reopening_truncated_manifest_removes_bad_tail_before_append(self):
        manifest = DetectionManifest(self.path, self.config)
        first = self.make_record()
        manifest.append(first)
        with self.path.open("ab") as handle:
            handle.write(b'{"interrupted":')
        reopened = DetectionManifest(self.path, self.config)
        second = self.make_record("race/b.jpg")
        reopened.append(second)
        reread = read_manifest(self.path)
        self.assertEqual(len(reread.records), 2)
        self.assertEqual(reread.records[-1], second)

    def test_truncated_header_is_rejected(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(b'{"record_type":')
        with self.assertRaises(ManifestFormatError):
            read_manifest(self.path)

    def test_malformed_complete_line_is_rejected(self):
        manifest = DetectionManifest(self.path, self.config)
        with self.path.open("ab") as handle:
            handle.write(b'{bad json}\n')
        with self.assertRaises(ManifestFormatError):
            read_manifest(self.path)

    def test_malformed_middle_line_is_rejected_even_if_tail_is_truncated(self):
        manifest = DetectionManifest(self.path, self.config)
        header = self.path.read_bytes()
        self.path.write_bytes(header + b'{bad}\n' + b'{"partial":')
        with self.assertRaises(ManifestFormatError):
            read_manifest(self.path)

    def test_unknown_schema_version_is_rejected(self):
        DetectionManifest(self.path, self.config)
        header = json.loads(self.path.read_text(encoding="utf-8").splitlines()[0])
        header["schema_version"] = MANIFEST_SCHEMA_VERSION + 1
        self.path.write_text(json.dumps(header) + "\n", encoding="utf-8")
        with self.assertRaises(ManifestFormatError):
            read_manifest(self.path)

    def test_invalid_config_fingerprint_is_rejected(self):
        DetectionManifest(self.path, self.config)
        header = json.loads(self.path.read_text(encoding="utf-8").splitlines()[0])
        header["config_sha256"] = "0" * 64
        self.path.write_text(json.dumps(header) + "\n", encoding="utf-8")
        with self.assertRaises(ManifestFormatError):
            read_manifest(self.path)

    def test_blank_line_is_rejected(self):
        DetectionManifest(self.path, self.config)
        with self.path.open("ab") as handle:
            handle.write(b"\n")
        with self.assertRaises(ManifestFormatError):
            read_manifest(self.path)

    def test_iter_records_preserves_append_order(self):
        manifest = DetectionManifest(self.path, self.config)
        a = self.make_record("race/a.jpg")
        b = self.make_record("race/b.jpg")
        manifest.append(a)
        manifest.append(b)
        self.assertEqual(list(manifest.iter_records()), [a, b])

    def test_error_record_round_trips(self):
        manifest = DetectionManifest(self.path, self.config)
        failed = self.make_record("race/bad.jpg", status="error", error="image unreadable")
        manifest.append(failed)
        self.assertEqual(read_manifest(self.path).records, (failed,))

    def test_read_only_create_flag_does_not_create_parent(self):
        path = self.root / "missing" / "manifest.jsonl"
        with self.assertRaises(FileNotFoundError):
            DetectionManifest(path, self.config, create=False)
        self.assertFalse(path.parent.exists())


if __name__ == "__main__":
    unittest.main()
