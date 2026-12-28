# Pretrained mapper saturation and label-free bias diagnostic

This follow-up to [the pretrained CPU evaluation](pretrained_cpu.md) uses the
same official YOLOv8n checkpoint, 64 COCO val2017 images, original annotations,
two CPU threads and 16 separate COCO train2017 calibration images. No training
of detector, morphology network, or gate; no held-out labels enter fitting.

## Why an untrained mapper saturates

[Paper v3](https://arxiv.org/html/2511.12976v3), Section IV-C Eqs.13–18, maps
three augmented complexity features through 3 Linear/BN/ReLU blocks and
a final sigmoid. Its nonnegative weight and BN-scale constraint preserves
nondecreasing mapping under frozen BN. Stage 1 bypasses quantization; Stage
2 transitions from 8 toward the learned policy; Stage 3 optimizes that policy
against the four-bit **target loss**, not a hard inference constraint.
At inference it rounds the learned continuous allocation to integers [2,8].

Repository generation starts with absolute Xavier(gain=.5) linear weights, all
linear biases +.1, and untrained BN (mean zero, variance one, affine scale one).
With nonnegative inputs and weights, positive offsets accumulate across
layers; sufficiently positive output logits produce sigmoid values above
11/12, so 2+6*sigmoid(z) >= 7.5 and round to 8 (threshold log(11)≈2.398).
Untrained morphology also affects the complexity inputs. Pretrained
YOLOv8n has no learned MCAQ mapper/BN or gate. The target in the constructor
does not enforce a budget on an adaptive forward call and the temperature
is 1. This is consistent with the method's training dependency, not proof
of paper-reported accuracy. Only a trained checkpoint can test that claim.

## Intervention (not proposed paper method)

Opt-in flag `--mapper-calibration` retains the identical default evaluator.
Before ordinary range calibration, collect the raw final linear logits by
feature level on **only** the same 16 training-split images with activation
quantization disabled. Find one global additive bias by bisection to minimize
the rounded equal-level mean gap to 4 bits on these fixed logits. This
preserves monotonicity and leaves all other parameters untouched. Then
run identical per-arm minmax EMA range calibration across the same verified
image IDs and freeze ranges. Because subsequent feature distributions change
under QDQ, the realized holdout budget may deviate from the fitted number.
Calibration is label-free and does not estimate detection loss.

The paired shuffled arm computes calibrated adaptive maps once for each
input and replays shuffled versions of those exact maps, preserving each
level's tile count and activation element budget. This isolates placement
at fixed map counts and shared frozen ranges. It is not another trained
baseline. No CUDA, TensorRT, actual low-bit convolution/storage or paper
training was tested. All reported values are from the same small fixed
validation subset; do not treat differences as statistically significant.
 
## Reproduction

Use the same environment and input preparation as [PR5](pretrained_cpu.md),
then add:
 
```bash
python -m mcaq_yolo.scripts.pretrained_cpu \
 --weights inputs/yolov8n.pt --val inputs/val \
 --calibration-images inputs/coco128/images/train2017 \
 --out outputs/mapper_diagnostic --mapper-calibration
```

## Untrained saturation: measured raw logits

All values below are from the **64 held-out evaluation images**, before
integer rounding (not the fitting images).

| Backbone layer | Tiles | Logit min | Median | Max | Continuous bit min–max |
|---|---:|---:|---:|---:|---:|
| 4 (C3) | 4096 | 7.747 | 8.847 | 9.177 | 7.997410–7.999380 |
| 6 (C4) | 1024 | 7.781 | 8.857 | 9.204 | 7.997496–7.999396 |
| 9 (C5) | 256 | 7.631 | 8.825 | 9.115 | 7.997090–7.999340 |

All 5,376 values exceed the 8-bit rounding boundary; the problem is
demonstrably the untrained mapper's saturated output, not reporting.
The fitted calibration-only offset was **−9.396565** and its fitted
equal-level mean was 3.999674. The held-out calibrated policy used mean
3.93913, with element-weighted mean 3.94503. Its allocation was not uniformly
4 bits, but only the 3/4/5 group appeared:

| Layer | 3-bit tiles | 4-bit tiles | 5-bit tiles | Mean |
|---|---:|---:|---:|---:|
| C3 | 452 | 3400 | 244 | 3.949219 |
| C4 | 117 | 841 | 66 | 3.950195 |
| C5 | 33 | 211 | 12 | 3.917969 |
| Total | 602 | 4452 | 322 | |

Widths 2, 6, 7 and 8 had zero counts on all levels; therefore the allowed
2–8 range does not imply that every width is used.

## Detection results (original COCO protocol)

| Arm | AP50 (%) | AP50:95 (%) | Policy mean bits | Element mean bits |
|---|---:|---:|---:|---:|
| FP32 direct and bypass | 60.5677 | 45.2235 | FP32 | FP32 |
| Uniform4 | 50.9062 | 39.2043 | 4 | 4 |
| Uniform8 | 51.2976 | 39.2760 | 8 | 8 |
| Untrained adaptive | 51.2976 | 39.2760 | 8 | 8 |
| Bias-calibrated adaptive | 50.5316 | 39.0561 | 3.93913 | 3.94503 |
| Same-map shuffled replay | 49.8915 | 38.0405 | 3.93913 | 3.94503 |

Compared with Uniform4, calibrated adaptive loses 0.375 AP50 points
and 0.148 AP50:95 points, at a slightly lower (not exactly matched) bit budget.
Compared with its **exact budget-matched shuffled replay**, the calibrated
placement is better by 0.640 AP50 and 1.016 AP50:95 percentage points.
This is a small positive diagnostic signal for placement under an untrained
feature score and a hand-calibrated bias, not a reproducible accuracy
improvement claim or evidence for the paper's trained method. A larger
held-out set and independent training seeds, with budget-matched controls
and trained MCAQ checkpoints, would be needed.

[Raw evidence with logits, counts, calibration IDs, AP and input digests](evidence/mapper_bias/results.json).
CPU tests: 165 passed, 7 skipped (CUDA).
