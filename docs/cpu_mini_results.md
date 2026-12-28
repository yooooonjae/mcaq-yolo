# CPU mini experiment: matched adaptive vs. uniform

**Purpose:** Exercise the real YOLO detector training, disjoint train/validation/test
pipeline, checkpoint selection, bit-budget diagnostics and seed-paired aggregate
CLI without downloading weights or requiring a GPU. This is a smoke experiment,
not an accuracy benchmark. The experiment was run on 2026-12-28.

## Protocol

- Deterministic generated data: 24 RGB 96×96 PNG scenes, each with one bright
  rectangular object against a low- or high-texture background. Labels are exact
  normalized pixel boxes, one class. Split-specific random streams (data seed
  20261228); train 12, validation 6, held-out test 6. Image and label hashes are
  recorded in [descriptor.json](evidence/cpu_mini/descriptor.json); no duplicates.
  No external images or training data were used.
- Random one-class YOLOv8n initialization, checkpoint seed 104729, bundled model
  architecture, the same checkpoint reused for all six runs. No ImageNet/COCO
  pretraining, no distillation; a teacher checkpoint is only supplied because the
  current trainer requires one even when distillation is disabled.
- Paired training seeds 3, 7, 11 for each of the `both` (adaptive) and `uniform`
  (uniform allocation) variants, with deterministic PyTorch settings and the
  same training setup. Each ran five epochs, batch 4, 96×96 inputs, AdamW 0.001
  cosine schedule, no LR warmup. Geometric/color/mosaic/mixup augmentation disabled.
  Curriculum warmup epoch 1, transition epoch 2, then Stage 3; target 4 bits
  (2–8 bounds), feature tiles per axis [8,4,2]. Equal realized training effort:
  60 processed samples/15 optimizer updates per run.
- `reference_voc` all-point precision-envelope AP; val mAP50 selects the best
  integer-endpoint checkpoint, then test is evaluated. Every run selected epoch 2
  (all tied at zero; the trainer retains the first eligible best checkpoint).
  Size AP is unavailable under this evaluator. CPU floating-point QDQ, **not**
  packed weights, integer convolution or hardware deployment.
- AMD EPYC 7763 CPU, PyTorch CPU 2.16.0, Python 3.12.16, Ultralytics 8.4.264,
  configured two Torch CPU threads and zero dataloader workers. Source base
  `c597723df111cb85a5fcea73f8f1aa97707757a6` plus the mini runner and then-current
  stats edits; an isolated source snapshot ensured all six runs had identical
  source fingerprints. See the descriptor for those exact fingerprints, input
  checkpoint/data YAML hashes, and dataset index digest. The final statistical
  CLI was invoked separately in the main working tree.

## Measured results

| Variant | Seed | Held-out AP50 | Held-out AP50:95 | Element mean bits | Last-epoch train loss | Training-loop seconds |
|---|---:|---:|---:|---:|---:|---:|
| both | 3 | 0 | 0 | 5.0 | 34.939 | 2.532 |
| both | 7 | 0 | 0 | 5.0 | 35.279 | 2.603 |
| both | 11 | 0 | 0 | 5.0 | 29.941 | 2.704 |
| uniform | 3 | 0 | 0 | 4.0 | 33.871 | 2.427 |
| uniform | 7 | 0 | 0 | 4.0 | 33.513 | 2.753 |
| uniform | 11 | 0 | 0 | 4.0 | 30.943 | 2.515 |

All schedules completed and all runs trained the endpoint policy. The new
paired CLI found all three pairs, no excluded runs, AP differences
[0, 0, 0], and no estimable t-based CI/p-values (zero observed difference
variance); BH had no testable p-values. The observed element-mean bit difference
was +1.0 for every pair, outside the declared 0.1-bit tolerance. The comparison
is **not precision matched**, even though both had a 4-bit target. The adaptive
selected endpoint maps were integer 5 bits, rather than diverse spatial
precision allocations in this run. Training loss decreased, but no validated
detection improvement can be concluded. Time is the reported training-loop
wall time, not end-to-end inference latency or GPU efficiency.

Evidence: [raw summary CSV](evidence/cpu_mini/summary.csv),
[per-run result and training-history summaries](evidence/cpu_mini/runs.json),
[paired statistical report](evidence/cpu_mini/paired_statistics.json)
(the archived report omits ephemeral absolute-path configuration; cohort SHA
references the original output), and
[experiment descriptor and provenance](evidence/cpu_mini/descriptor.json).

## Reproduce

From the repository root with CPU PyTorch and project dependencies installed:

```sh
python -m mcaq_yolo.scripts.cpu_mini --output-dir outputs/cpu-mini
python -m mcaq_yolo.experiments --output-dir outputs/cpu-mini --paired-stats
python -m pytest mcaq_yolo/tests/test_cpu_mini.py -q
```

Always use a fresh output directory; generated images, labels, checkpoint,
per-seed config/manifest/index/history/results, summary/aggregate, and paired
statistics are written in that run directory. CPU time/serialization bytes can
vary between machines/versions. The source fingerprint is for each actual
run, not a claim of bit-exact reproducibility across all environments.

## Limits and paper comparison

This tiny, fixed-seed, one-class synthetic dataset with random initialization,
disabled KD, and only 15 updates per run is intentionally not a substitute for
CSE/Pascal/COCO or the original 300-epoch protocol. Three seeds only estimate
training randomness conditional on these same 24 images, not population
generalization. The observed all-zero AP is an inconclusive result, not evidence
for equivalence. No original arXiv v3 performance, accuracy, latency, GPU
kernel, memory, compression or energy results were reproduced. The experiment
mechanically exercises paired comparison and explicitly flags lack of precision
matching; it does not reproduce any Table V ablation row or Table VI result.
See [CPU validation scope](cpu_validation.md).
