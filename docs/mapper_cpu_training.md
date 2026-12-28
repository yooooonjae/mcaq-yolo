# Frozen-detector CPU mapper training pilot

This experiment addresses whether the repository’s learned bit-allocation path
actually receives a task-related gradient. It is **not** full paper QAT,
does not use the original safety dataset or reproduce reported accuracy,
and neither quantizes detector weights nor implements native integer inference.

## Predeclared setup

Same pretrained YOLOv8n checkpoint, seed 42, FP32 weights, 640 square input,
C3/C4/C5 (grids 8/4/2), identity spatial gate as prior diagnostics. The first
16 numeric IDs from COCO128 train2017 are exclusively calibration, then the
next 32 numeric IDs are training. The training script receives the class YAML
only as Ultralytics loader metadata; it consumes images, not detection labels.
Training and calibration IDs and each input file SHA256 are recorded.
The held-out COCO val2017 images are never loaded by the training script.
COCO128 overlaps the pretrained detector's original training distribution.

The initial scalar bias is fitted on the calibration prefix to target an
average 4-bit allocation then the per-channel min/max range statistics are
calibrated on that same prefix and frozen. The student wrapper alone dispatches
the fractional QDQ path; all children remain in eval mode, including
the detector, morphology network, and mapper BN (BN affine parameters
are trainable; running statistics are frozen). The optimizer sees only mapper
parameters, and monotonic weight constraints are re-applied after each update.
Three epochs of 32 single-image steps each, fixed deterministic order, Adam
0.0005. Raw Detect head MSE against the FP32 copy (repository
`kd_logit_loss`) plus 10 times squared deviation of equal-level average
continuous precision from 4. No training labels, no held-out tuning, no
accuracy-based early stopping. This is intentionally a short diagnostic.

## Reproduction

Use exactly the checkpoint, COCO128 and environment described in
[pretrained CPU evaluation](pretrained_cpu.md), then run:

```bash
python -m mcaq_yolo.scripts.train_mapper_cpu \
 --weights inputs/yolov8n.pt \
 --images inputs/coco128/images/train2017 \
 --data inputs/val/data.yaml --out outputs/mapper_training
```

The output `mapper.pt` is the plain mapper state_dict and is independently
loadable with `torch.load(..., weights_only=True, map_location="cpu")`.
Use the same seed and initial detector to reconstruct the model and rerun
range calibration identically for all evaluation modes. The SHA256 of
this run's mapper checkpoint is
`d13aad05653494e4e1982618062a8f1bce6c103be79ea3a555e047ff9eb82486`.
The training-produced floating tensors are not integer deployment weights.

## Actual observations

| Epoch | Raw KD MSE | Budget MSE | Objective |
|---|---:|---:|---:|
| 1 | 0.382333 | 0.049487 | 0.877205 |
| 2 | 0.383544 | 0.022862 | 0.612165 |
| 3 | 0.383237 | 0.028527 | 0.668505 |

The run completed 96 updates in 50.11 seconds. KD-only gradient L2 norm at the
first step (before adding the budget gradient) was **1.504265**; every full
objective step also had nonzero finite mapper gradient. Learned mapper maximum
absolute state change from the bias-only initialization was **0.00734838**.
The detector, morphology network, and quantizer ranges/buffers each had
exactly zero maximum absolute state change; no frozen parameter received
a gradient. The total objective improved over epoch 1, but KD alone did not.
This proves the loss is differentiable to the mapper, not that detection
accuracy improved.

Final integer inference over the 32 **training images** (not held-out):
policy mean 3.999674, element-weighted mean 4.013393. Across all 2,688
tiles: 252 at 3 bits, 2,135 at 4 bits, 301 at 5 bits; zero at 2/6/7/8.

| Feature layer | 3-bit | 4-bit | 5-bit |
|---|---:|---:|---:|
| C3 | 181 | 1652 | 215 |
| C4 | 53 | 383 | 76 |
| C5 | 18 | 100 | 10 |

Full [machine-readable training log](evidence/mapper_training/training.json)
contains per-step objectives, gradients, split IDs, hashes, per-epoch
diagnostics, final integer allocation and state-change invariants. A
focused regression test checked split validation and selective parameter
freezing (1 passed). Held-out AP belongs to the independent evaluation,
rather than this training-only experiment.
