TrackVision Batch 1: detection schemas and deterministic image IDs

Extract this ZIP at the TrackVision repository root. It contains these paths:
  src/detection/__init__.py
  src/detection/schemas.py
  src/detection/image_ids.py
  tests/test_detection_schemas.py
  tests/test_image_ids.py

No existing project files are replaced; these are new files matching the
currently empty Batch 1 placeholders.

After extraction, from the TrackVision PowerShell project root run:
  python -m unittest tests.test_detection_schemas tests.test_image_ids -v
  python -m unittest discover -s tests

Review the results before staging or committing these files.
