# Expanded CPU validation and mapper-only diagnostic

This experiment builds on PR #6 and the activation audit and mapper-only training in PR #7. It is a diagnostic, **not** reproduction
of the paper's full end-to-end QAT, historical CSE weights or native integer
kernels.

## Protocol

The predeclared selection is the 500 lowest numeric IDs among all 5,000
original COCO val2017 images, without label screening; the 64 images tested
in PR #5/#6 are a subset, not independent confirmation. Source image and
annotation provenance remain as in [pretrained_cpu.md](pretrained_cpu.md).
The [full data manifest](evidence/mapper_500/val_manifest.json) contains
image/label hashes and license IDs. Original annotations: 3,541 instances,
37 crowd, 78 noncrowd classes. Only categories with ground truth contribute
to COCOeval AP. No overlap in image IDs
with the entire COCO128 training pool. The first 64 manifest entries match
the previous experiment exactly.

Use the same immutable official YOLOv8n checkpoint SHA256
`f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`,
CPU FP32 640×640 square preprocessing, multi-label NMS, confidence .001,
IoU .7, maxDet 300 before COCOeval's maxDets100. All evaluated activation
QDQ arms use the repository's original per-channel EMA range calibration,
16 identical COCO128 images, gate disabled. The independent activation
range audit examines alternatives separately.

Reproduction after following previous environment/weight instructions:
```bash
python -m mcaq_yolo.scripts.pretrained_coco_inputs \
  --archive inputs/coco2017labels.zip --output inputs/val500 --count 500
python -m mcaq_yolo.scripts.pretrained_cpu \
  --weights inputs/yolov8n.pt --val inputs/val500 \
  --calibration-images inputs/coco128/images/train2017 \
  --learned-mapper docs/evidence/mapper_training/mapper_state.pt \
  --out outputs/val500 --threads 2 --mapper-calibration \
  --modes direct_fp32 repo_fp32_bypass uniform4 uniform8 adaptive_untrained \
  adaptive_bias_calibrated adaptive_learned adaptive_learned_shuffled
```
The small checkpoint contains only the trained mapper state, not YOLOv8n
weights, and is loaded via `torch.load(weights_only=True)`.
It is generated from the fixed training/calibration split described in
the [training evidence](evidence/mapper_training/training.json). For independent
runs use `--modes direct_fp32 repo_fp32_bypass`, `--modes uniform4 uniform8`,
`--modes adaptive_untrained`, and
`--modes adaptive_learned adaptive_learned_shuffled`, and
`--mapper-calibration --modes adaptive_bias_calibrated` with separate output
directories. Merge only compatible results using:
```bash
python -m mcaq_yolo.scripts.merge_pretrained_runs \
  --runs outputs/val500_fp32/results.json outputs/val500_uniform/results.json \
  outputs/val500_adaptive/results.json outputs/val500_learned/results.json \
  outputs/val500_bias/results.json \
  --output outputs/val500_merged.json
```

## Measured endpoint

| Arm | AP50 (%) | AP50:95 (%) | Policy mean bits | Element mean bits |
|---|---:|---:|---:|---:|
| FP32 direct | 56.0931 | 40.4790 | FP32 | FP32 |
| FP32 repo bypass | 56.0931 | 40.4790 | FP32 | FP32 |
| Uniform4 | 45.3865 | 33.0556 | 4.00000 | 4.00000 |
| Uniform8 | 46.0547 | 33.6419 | 8.00000 | 8.00000 |
| Untrained adaptive | 46.0547 | 33.6419 | 8.00000 | 8.00000 |
| Bias-calibrated adaptive (no optimized mapper) | 45.4336 | 33.2581 | 3.92966 | 3.93616 |
| Mapper-only trained adaptive | 45.3625 | 33.0572 | 3.97333 | 3.98029 |
| Same learned maps, shuffled replay | 45.7013 | 33.2416 | 3.97333 | 3.98029 |

There are exactly 42,000 tiles in each arm (500 × [64+16+4]).
FP32 bypass decoded predictions exactly match direct FP32 (max absolute
difference: 0). The untrained adaptive policy still selects 8 bits for
all tiles. The learned model and its shuffled replay use exactly the same
tile histogram **on every image at every level**, and the same budget.
The trained mapper's level distributions were:

| Layer | 3-bit | 4-bit | 5-bit |
|---|---:|---:|---:|
| C3 | 3,332 | 25,944 | 2,724 |
| C4 | 822 | 6,364 | 814 |
| C5 | 285 | 1,550 | 165 |
| Total | 4,439 | 33,858 | 3,703 |

No 2, 6, 7, or 8-bit tiles occurred in the learned arm.
The bias-only counterpart uses 4,768 / 35,035 / 2,197 tiles at 3/4/5 bits.
The trained pilot gets essentially the same AP as Uniform4 at a slightly
lower (not exactly matched) bit budget. Compared with bias-only allocation,
training loses 0.071 AP50 and 0.201 AP50:95 percentage points while using
slightly more bits. Compared with exact-budget randomized spatial placement,
learned placement loses 0.339 AP50 and 0.184 AP50:95 points. **No accuracy
improvement is established by the trained mapper.** This does not disprove
the paper's separately trained full network, but the earlier 64-image
positive bias-placement diagnostic must not be presented as generalized
or as confirmation of that method.

All arms completed successfully. Input tensor digests, checkpoint and
annotation hashes, 500 validation IDs, 16 calibration IDs, trained mapper
hash, 32 disjoint training IDs, and exact shuffle budget were checked against
their manifests. Summed wall time across all arms about 1,180 seconds
(arms ran partly concurrently, each with two torch threads), not an
inference-latency benchmark. One mapper training seed, one deterministic
image subset: confidence intervals/significance were not calculated; no
per-image raw prediction cache was persisted for resampling, and the
observed differences must be treated as descriptive. This evaluator tests
FP32-compute simulation of activation QDQ, not true integer weights, kernels,
model size, or deployment performance.

[Complete validation results, elapsed times, per-level histograms, input
digests and AP by object size](evidence/mapper_500/results.json).

Full local CPU regression suite: 170 passed, 7 CUDA-gated skips.
