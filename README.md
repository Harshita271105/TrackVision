# TrackVision

**Offline Race Bike Identification and Image Grouping**

TrackVision is a Windows desktop application for organizing large
collections of motorcycle-racing photographs. It scans a source
directory, detects motorcycle/rider regions, extracts visual and
race-number signals, groups related detections into bike clusters, and
exports copies of the original photographs into reviewable folders.

The application is designed to run locally. Processing is configured for
offline model use; photographs and generated features should remain on
the local machine.

> **Project status:** Active development. The current implementation has
> been exercised with a synthetic 20-image smoke-test set and the
> automated test suite. This is not yet evidence of production accuracy
> on a full race-day collection.

## Key capabilities

-   Recursively scan an input folder and its subfolders.
-   Process JPG, JPEG, and PNG images.
-   Detect motorcycle regions using an RT-DETR-based adapter.
-   Extract race-number candidates with offline OCR.
-   Generate visual embeddings and multi-region features.
-   Combine visual similarity and OCR signals during bike clustering.
-   Support an optional expected-bike-count hint; the count is not
    required.
-   Save intermediate processing state so an existing job can be
    resumed.
-   Review clusters and manually rename, merge, split, or move
    detections/images.
-   Export organized copies, CSV/JSON reports, and cluster contact
    sheets.
-   Keep source photographs unchanged; export uses copy or hard-link
    mode.
-   Provide a PySide6 desktop interface and a Windows packaging
    configuration.

## Technology

  -----------------------------------------------------------------------
  Area                                Implementation
  ----------------------------------- -----------------------------------
  Language                            Python

  Desktop UI                          PySide6 / Qt

  Object detection                    RT-DETR adapter

  OCR                                 EasyOCR adapter and enhanced
                                      race-number parsing

  Visual features                     DINOv2-based embedding adapter and
                                      multi-region features

  Similarity search                   NumPy / FAISS components

  Clustering                          Multi-signal scalable clustering

  Export                              Python filesystem operations, CSV,
                                      JSON, contact sheets

  Packaging                           PyInstaller
  -----------------------------------------------------------------------

The adapters are configured for local model use. Model weights are not
the same as source code and may need to be provisioned locally before
running the application. Follow the project's model-bundling workflow
and ensure the model files are available on the target machine before
using offline mode.

## Project structure

``` text
TrackVision/
├── data/                       # Local input/test data (not committed)
├── docs/                       # Project documentation
├── experiments/                # Benchmark and visualization utilities
├── logs/                       # Local logs (not committed)
├── models/                     # Local model weights (not committed)
├── scripts/
│   └── bundle_models.py         # Model-bundling utility
├── src/
│   ├── association/             # Bike/rider association
│   ├── clustering/              # Similarity and scalable clustering
│   ├── detection/               # Image detection, crops and manifests
│   ├── embeddings/              # Embedding extraction, storage and retrieval
│   ├── export/                  # Folder organization and contact sheets
│   ├── gui/                     # PySide6 desktop application
│   ├── ocr/                     # Race-number OCR
│   ├── pipeline/                # End-to-end job orchestration
│   ├── review/                  # Review state and manual edits
│   ├── config.py                # Pipeline configuration
│   └── main.py                  # Application entry point
├── tests/                       # Unit and integration tests
├── requirements.txt
├── TrackVision.spec             # PyInstaller specification
└── build_windows.bat            # Windows build helper
```

## Requirements

-   Windows 10 or Windows 11.
-   Python 3.11 is the development version used for validation.
-   Install the Python dependencies listed in `requirements.txt`.
-   Sufficient disk space for source photographs, local model weights,
    intermediate crops/features, and exported copies.
-   A compatible GPU may improve throughput; CPU execution is supported
    by the configured pipeline. Actual performance depends on the model,
    image dimensions, storage, and hardware.

The original project brief describes a target workload of approximately
30,000 photographs and around 80 bikes. **That workload target has not
been benchmark-validated by the synthetic smoke test.** Run the supplied
benchmark tools on representative, authorized data before making
performance claims.

## Setup

Open PowerShell in the project directory.

``` powershell
# Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install project dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Provision the required model weights locally using the project's
approved model-bundling process. The application is intended to run
without network access during photo processing; do not assume that
installing Python packages alone provisions all model weights.

## Run the desktop application

``` powershell
python -m src.main
```

To open an existing job in the review workspace:

``` powershell
python -m src.main --open-job "C:\path\to\TrackVision_Job"
```

## Command-line mode

A headless pipeline run can be started with:

``` powershell
python -m src.main --cli `
  --input "C:\path\to\input_photos" `
  --output "C:\path\to\job_output"
```

Available command-line options:

  Option                         Description
  ------------------------------ -----------------------------------
  `--expected-bikes N`           Optional expected bike-count hint
  `--device auto\|cpu\|cuda`     Select processing device
  `--copy-mode copy\|hardlink`   Choose export transfer mode
  `--det-batch-size N`           Detection batch size
  `--emb-batch-size N`           Embedding batch size
  `--no-recursive`               Do not scan subfolders
  `--no-ocr`                     Disable OCR
  `--no-contact-sheets`          Skip contact-sheet generation

The CLI requires both `--input` and `--output` when `--cli` is supplied.

## Output layout

Exports are written beneath the job's output directory. A completed
export contains folders similar to:

``` text
TrackVision_Output_<timestamp>/
├── Bike_001_#46/
├── Bike_002_#27/
├── Multiple_Bikes/
├── Unsorted/
├── Contact_Sheets/
└── Reports/
    ├── manifest.csv
    ├── manifest.json
    ├── summary.json
    └── export_status.json
```

-   `Bike_*` folders contain copies or hard links for images routed to
    one bike.
-   `Multiple_Bikes/` contains original images in which more than one
    bike cluster is represented.
-   `Unsorted/` is intended for images that cannot be assigned
    confidently.
-   `Contact_Sheets/` contains cluster thumbnail sheets.
-   `Reports/` contains export manifests, summary information, and
    export verification status.

An image containing multiple bikes is exported once to `Multiple_Bikes`;
its associated bike clusters can still be represented in the review
workspace and contact sheets. Review edits should be re-exported to
regenerate the organized output and reports.

## Review workflow

The desktop review workspace provides cluster browsing and manual
correction tools. The implemented review actions include:

-   Rename a cluster or associate a rider name.
-   Merge selected clusters.
-   Split selected detections into a new cluster.
-   Move selected images/detections to another cluster or to the
    unsorted group.
-   Undo and redo review edits.
-   Re-export folders, contact sheets, and reports after review.

Always inspect the resulting manifest and output folders after making
manual changes.

## Resume and data safety

-   Job state and review state are stored locally in the job directory.
-   The pipeline uses resumable processing records for supported stages.
-   The exporter is designed to copy or hard-link source files; it must
    not move or modify source photographs.
-   Keep input photographs, model weights, crops, embeddings, job state,
    and generated manifests out of public version control.
-   Back up important job directories before manual review or re-export.

## Tests

Run the full test suite from the repository root:

``` powershell
python -m unittest discover -s tests -v
```

The project owner reported **584 tests passing with 1 skipped** during
the December 2026 development validation. Re-run the suite after making
changes; test counts and results can change as the project evolves.

A synthetic 20-image dataset was used for a pipeline and GUI smoke test.
Synthetic data is useful for checking application flow, but it does not
establish recognition accuracy on real race photography.

## Current limitations and validation still required

-   Recognition quality must be evaluated on representative, authorized
    race photographs covering different angles, distances, lighting,
    motion blur, occlusion, rain, and crowded scenes.
-   Similar bikes, matching team liveries, hidden or unreadable race
    numbers, and multiple bikes in one frame require careful human
    review.
-   The 30,000-image / approximately 80-bike target requires a separate
    benchmark on representative hardware; no throughput guarantee is
    made here.
-   RAW formats (CR2, NEF, ARW) were described as a stretch goal in the
    project brief and are not claimed as supported by this README.
-   A successful synthetic smoke test does not establish production
    readiness.
-   Before distribution, validate model and dependency licenses for the
    intended commercial use and document the exact model versions and
    license terms.

## Model and dependency licenses

Review the licenses for every model checkpoint, pretrained weight, and
Python dependency before commercial distribution. Record the exact model
identifier, version/revision, source, and license in the project's
documentation once verified. This README does not make a blanket claim
that all third-party models or weights are commercially licensed.

## Confidentiality

This project was developed for an internship assignment. Treat company
photographs, datasets, crops, embeddings, manifests, job files,
credentials, and non-public project information as confidential. Do not
upload company data or derived artifacts to public repositories or
external AI services. Share source code only in accordance with the
project owner's and company's authorization.

------------------------------------------------------------------------

**TrackVision --- Offline Race Bike Identification and Image Grouping**
