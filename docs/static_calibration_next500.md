# Static activation calibration on an independent 500-image COCO cohort

This follow-up tests the calibration diagnosis from [PR #7](activation_audit.md)
and the same frozen-detector mapper checkpoint from [PR #8](mapper_500_validation.md).
It does not retrain the detector, mapper or morphology network.

## Predeclared cohort and protocol

Take ascending numeric ranks **501–1000** among the full 5,000 COCO val2017
image IDs. The earlier 500 were ranks 1–500. No label, visual content or
prediction-based screening. New original annotation count: 3,663, including
50 crowd; 79 noncrowd classes. Byte SHA256 and ID intersections are zero
with previous validation cohort and all 48 previously used training and
calibration images. All 500 new image SHA256 hashes are unique. The
[dataset manifest](evidence/static_calibration_next500/val_manifest.json)
lists original image IDs, file hashes, individual image license IDs and
source archive hashes. No dataset images or labels are redistributed.

All arms retain the immutable official YOLOv8n FP32 weights, RGB square
640×640 preprocessing, no TTA, gate disabled, batch one, original COCO
annotations, multi-label NMS confidence .001, IoU .7, maxDet300 before
COCOeval maxDets100 used in the earlier experiments. The learned arm loads
the prior mapper-only state_dict unchanged; bias-only uses the prior
calibration-only fit without optimization. Seed 42.

All range calibrations use the **same 16** disjoint training images in the
same order. Baseline original EMA is unchanged (momentum .99, reference
calibration procedure); it accounts for upstream range changes as the
repository originally implements them. Alternative declared before inspecting
new data: per-channel min/max envelope, collected in **three sequential
passes**, one each for C3, C4 and C5. C3 freezes after observing every
training input. Then C4 observes actual feature distributions with C3
already quantized to the immutable calibrated range; C5 observes actual
features with both earlier taps frozen. Other taps not yet calibrated remain
dynamic during collection. The selected tap's ranges freeze only after
processing every calibration image. Thus downstream ranges are conditional
on the same frozen upstream policy used at inference. No held-out features
or annotations are used to fit ranges, no calibration-data search.
This preserves the default/reference training code, adding only an opt-in
CPU evaluator option. This is an alternative calibration procedure, not
native integer execution or reproduction of the paper's original trained
model.

## Reproduce

Follow the [environment/weight and prior mapper instructions](mapper_500_validation.md).
Then:
```bash
python -m mcaq_yolo.scripts.pretrained_coco_inputs \
  --archive inputs/coco2017labels.zip --output inputs/val500_next --offset 500 --count 500
python -m mcaq_yolo.scripts.pretrained_cpu \
  --weights inputs/yolov8n.pt --val inputs/val500_next \
  --calibration-images inputs/coco128/images/train2017 \
  --out outputs/next500_fp32 --modes direct_fp32 --threads 2
for method in ema envelope; do
  python -m mcaq_yolo.scripts.pretrained_cpu \
    --weights inputs/yolov8n.pt --val inputs/val500_next \
    --calibration-images inputs/coco128/images/train2017 \
    --out outputs/next500_${method}_uniform --activation-calibration "$method" \
    --modes uniform4 uniform8 --threads 2
  python -m mcaq_yolo.scripts.pretrained_cpu \
    --weights inputs/yolov8n.pt --val inputs/val500_next \
    --calibration-images inputs/coco128/images/train2017 \
    --learned-mapper docs/evidence/mapper_training/mapper_state.pt --mapper-calibration \
    --out outputs/next500_${method}_adaptive --activation-calibration "$method" \
    --modes adaptive_learned adaptive_bias_calibrated adaptive_learned_shuffled --threads 2
done
python -m mcaq_yolo.scripts.compare_static_calibrations \
  --fp32 outputs/next500_fp32/results.json \
  --ema outputs/next500_ema_uniform/results.json outputs/next500_ema_adaptive/results.json \
  --envelope outputs/next500_envelope_uniform/results.json outputs/next500_envelope_adaptive/results.json \
  --prior-manifest docs/evidence/mapper_500/val_manifest.json \
  --next-manifest inputs/val500_next/manifest.json \
  --training docs/evidence/mapper_training/training.json \
  --output outputs/next500_comparison.json
```

## Eleven completed evaluation arms (original COCO annotations)

FP32 reference: **AP50 55.7724%, AP50:95 40.8110%**.

| Mode | EMA AP50 | Envelope AP50 | Δ AP50 (pp) | EMA AP50:95 | Envelope AP50:95 | Δ AP50:95 (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Uniform4 | 45.5322 | 51.6498 | +6.1176 | 33.2715 | 37.7822 | +4.5106 |
| Uniform8 | 46.4747 | 53.8092 | +7.3344 | 33.8689 | 39.4760 | +5.6071 |
| Trained adaptive mapper | 45.9626 | 50.8142 | +4.8516 | 33.5143 | 37.1454 | +3.6311 |
| Bias-only adaptive mapper | 45.8113 | 50.9766 | +5.1653 | 33.4149 | 37.1011 | +3.6863 |
| Same learned maps, shuffled | 45.7436 | 51.6488 | +5.9053 | 33.4496 | 37.5951 | +4.1455 |

All AP values are percentages; effect columns are percentage points. The
new envelope recovers approximately 78.9% of the original U8 AP50 loss and
80.8% of its AP50:95 loss relative to FP32. U8 remains 1.3351 AP50:95
points below FP32. The new procedure is static, not a per-image dynamic
oracle.

| Mode | EMA policy bits | EMA element bits | Envelope policy bits | Envelope element bits |
|---|---:|---:|---:|---:|
| Uniform4 | 4.00000 | 4.00000 | 4.00000 | 4.00000 |
| Uniform8 | 8.00000 | 8.00000 | 8.00000 | 8.00000 |
| Trained adaptive | 3.98714 | 3.98984 | 3.95368 | 3.96709 |
| Bias-only adaptive | 3.94420 | 3.94627 | 3.91282 | 3.92645 |
| Learned shuffle | 3.98714 | 3.98984 | 3.95368 | 3.96709 |

Each mode covers 42,000 tiles. For learned adaptive and per-image paired
shuffle, the integer tile histogram is **exactly** matched per feature level;
all calibrated range vector digests match between those two arms within
each protocol:

| Method | 3-bit | 4-bit | 5-bit |
|---|---:|---:|---:|
| EMA learned/shuffle | 4,354 | 33,762 | 3,884 |
| Static learned/shuffle | 4,583 | 33,858 | 3,559 |
| EMA bias-only | 4,675 | 34,944 | 2,381 |
| Static bias-only | 4,906 | 34,938 | 2,156 |

No 2-, 6-, 7-, or 8-bit tiles appeared in the adaptive arms. Uniform arms have
all tiles at the stated width. Precision matching is exact for the paired
shuffle intervention and approximate for adaptive vs Uniform4.

## Interpretation and limits

- Correcting the range calibration materially improves **every** evaluated
  quantized arm on this independent cohort, including identical-bit U4/U8.
  This supports the preceding small-cohort clipping diagnosis.
- With improved calibration, short-pilot trained MCAQ still trails Uniform4
  by 0.8355 AP50 points and 0.6368 AP50:95 points, while using slightly
  fewer bits. Bias-only is close to trained MCAQ (0.0443 AP50:95 points lower)
  and uses slightly fewer bits. The 96 prior optimization updates did not
  demonstrate an accuracy gain across metrics.
- Under the exact matched shuffle, static learned placement is worse by
  0.8346 AP50 / 0.4497 AP50:95 points. Under original EMA, learned placement
  is slightly better (+0.2191/+0.0647), a small descriptive difference.
  Thus this test does not establish a reliable spatial placement advantage.
- These are a deterministic 500-image cohort and one frozen mapper training
  seed; no confidence intervals were computed. Not a full paper retraining,
  native W/A low-bit hardware, final deployment performance, or a claim
  about the construction dataset.
- All 11 predeclared arms completed. Data, calibration, and trained mapper
  hashes were verified, all observed input tensor digests match, and three
  frozen range layers each saw all 16 calibration images. Summed per-arm
  elapsed time 1535.98 seconds (partly concurrent); not latency benchmarking.

[Full machine-readable results with calibration summaries, vector digests,
layer bit histograms and original COCO AP](evidence/static_calibration_next500/results.json).
[Exact-split prior/training hash disjointness audit](evidence/static_calibration_next500/disjointness.json).
Full local CPU suite: **181 passed, 7 CUDA-gated skips**.
