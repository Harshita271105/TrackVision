RT-DETR CPU Benchmark Baseline

1. Purpose and Scope
This document records the initial, repeatable CPU inference baseline for
the provisional RT-DETR detector used in TrackVision. It provides a
reference point for evaluating future changes. It is a preliminary
engineering baseline, not a claim of production-scale throughput or
detector quality.

2. Environment
Component                  Configuration
Operating system           Windows 10 (10.0.19045)
CPU                        Intel Core i3-1005G1 @ 1.20 GHz
Logical CPU count          4
System RAM                 8 GB
Python                     3.11.9
PyTorch                    2.15.0+cpu
Transformers               5.26.0
CUDA                       Unavailable
PyTorch intra-op threads   2
PyTorch inter-op threads   2

All inference measurements were collected on CPU.
3. Model and Input Configuration
  Setting                                    Value
  Model checkpoint                           PekingU/rtdetr_r18vd
Input image                                data/raw/race_01.jpeg
EXIF-corrected image dimensions            120 × 67 pixels
Confidence threshold                       0.3
Warm-up iterations                         2
Measured iterations                        10
Benchmark label                            baseline-v1
Image loading during measured iterations   Disabled

The detector is provisional. It uses COCO classes, including person
(class ID 0) and motorbike (class ID 3).

4. Benchmark Methodology
The benchmark runner is experiments/rtdetr_probe/bench_probe.py.

The model and processor are loaded once. Two warm-up inference runs are
executed and excluded from the reported statistics. Ten measured runs
are then performed on the same image.

Per-run inference time is the sum of preprocessing, model forward pass,
and postprocessing. Image loading is excluded from per-run timing. The
benchmark also records process-memory checkpoints and checks whether
detection fingerprints remain consistent across runs.

Fingerprint comparison checks repeatability within this benchmark. It
does not independently establish detection accuracy or prove parity with
another inference implementation.

5. Results
Stage timings
  Stage                Mean (ms)   Median (ms)     Min (ms)      Max (ms)    Std. dev.
(ms)
  Preprocessing             13.6           5.4          4.3          66.7         19.7

  Forward pass           1,220.4       1,145.6        968.7       1,722.6        278.1

  Postprocessing             2.7           1.2          0.9          13.9          4.1
Total            1,236.7   1,153.0    978.4   1,729.4    272.9
inference
Throughput derived from mean total inference time is approximately
0.809 images per second (1 / 1.2367 seconds). This is an
arithmetic result from these repeated single-image measurements, not a
forecast of end-to-end dataset processing speed.
Memory
  Metric                                      Result
  Peak working set at final checkpoint     437.9 MiB

Memory figures describe the complete Python process, including libraries
and the model. The process working set can change during execution, and
memory released by Python may not immediately be returned to Windows.

6. Detection Consistency
At confidence threshold 0.3:
- Detection count: 3 in every run.
- Detected classes: 2 person, 1 motorbike.
- Detection fingerprints: identical across all 12 runs (2 warm-up plus
  10 measured).
Fingerprint: 73e46f8288db4172

The fingerprint uses rounded detection scores and bounding boxes. This
demonstrates repeatability for this benchmark input and configuration;
it does not prove that the detections are correct.

7. Initial Observations
The forward pass accounts for approximately 98.7% of mean total
inference time. It is therefore the dominant measured stage in this
baseline.

Preprocessing and postprocessing account for a much smaller share of
measured inference time.

The forward-pass standard deviation is 278.1 ms, indicating noticeable
variation across the ten measured runs. Comparisons with future
experiments should consider the full distribution and repeat the
benchmark under comparable conditions.

No model, preprocessing, inference, or runtime optimization is included
in this baseline.

8. Limitations
- Only one image was benchmarked.
- The image is very small (120 × 67 pixels).
- The results do not establish performance on full-resolution racing
  photographs.
- The results do not establish throughput for large image collections
  or concurrent workloads.
- The benchmark measures inference stages; it does not represent
  complete application latency, including file scanning, image
  decoding per file, embedding extraction, vector indexing, API
  overhead, or desktop UI operations.
- Detection repeatability is not a measure of detection accuracy.
- The detector is still provisional and has not been selected through
  representative dataset evaluation.

9. Future Optimization and Comparison Log
Use this section to record future experiments only after they have been
run and verified. Compare experiments against baseline-v1 using the
same input, confidence threshold, hardware, and benchmark methodology
wherever possible.
  Experiment      Configuration/change    Mean total        Mean   Throughput Detection        Notes
(ms)     forward   (images/s) parity/quality
(ms)
  baseline-v1   Initial RT-DETR CPU        1,236.7     1,220.4        0.809 3 detections;    One 120
baseline; no                                                identical        × 67
optimization                                                fingerprints     image
across 12 runs
Future entries should include the number of warm-up and measured
iterations, input image dimensions, model/checkpoint, confidence
threshold, and any changes to the execution environment. Do not compare
results as equivalent if these conditions differ without documenting the
differences.

10. Baseline Artifact
The machine-readable benchmark report was generated at:

output/baseline_v1.json

The output/ directory is ignored by Git, so this JSON report remains a
local experiment artifact unless deliberately archived separately.