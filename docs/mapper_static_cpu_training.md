# Foreground-aware mapper-only CPU pilot with static envelope ranges

This is a constrained experiment, not original-paper QAT. The detector
is the same pretrained YOLOv8n checkpoint as the earlier CPU results.
The morphology network is fixed at its seed-42 initialization and the
soft gate disabled. All detector, morphology, quantizer range and mapper
BN running buffers remain frozen throughout optimization. Only mapper
parameters, including affine BN parameters, are trainable.

## Setup fixed before testing

- COCO128 train2017: first 16 ascending image IDs for calibration; next 80
  for optimization; last 32 for development. No held-out COCO val2017
  image is read during fitting or development. The class metadata YAML
  specifies the data loader's 80 labels, but actual annotations are not
  consumed for the loss.
- Two fixed training order seeds, 20261228 and 20261229; both initialize
  the same morphology and mapper with seed 42. The optimizer shuffles
  each epoch only within its 80 optimization images. Stop at fixed epoch
  8; do not select between seeds or epochs from holdout results.
- Label-free bias centering on the 16 calibration images avoids sigmoid
  saturation. Sequential layerwise static minmax envelope on these same
  16 images then captures per-tap input extrema and freezes ranges.
- CPU float32, 640×640, batch size 1, Adam lr=.0005. Three feature
  taps 8/4/2 grids. No quantized detector weights or native integer
  execution. Fractional QDQ dispatch in wrapper only (all children eval).
- Optimize raw head distributions against an FP32 frozen teacher:
  actual DFL logits (4×16 bins per anchor), 80 class logits. For each
  image select teacher top100 anchors by maximum sigmoid class confidence.
  Compute DFL KL averaged over four coordinates, and MSE on the teacher's
  top3 class logits at each selected anchor, weighted over anchors by
  normalized teacher confidence. Include 0.05× all-class MSE on remaining
  anchors. The task loss is their sum; add 2× each squared deviation of
  differentiable equal-level and actual activation element-weighted mean
  bits from 4. Nonnegative monotonic weights and BN scales are enforced
  after each update.
- After fixed epoch8, recalibrate static ranges on the same first16
  using the final mapper and evaluate the 32 development images, with no
  parameter or range changes from development. This reports integer map
  allocation and teacher proxy (not ground-truth AP). Frozen training
  ranges and post-training recalibrated ranges may differ, by design.
- Independently evaluate both fixed checkpoint seeds, no selection by
  held-out results.

## Commands

Prepare checkpoint and COCO128 as in the previous diagnostics, then run:

```bash
python -m mcaq_yolo.scripts.train_mapper_static_cpu \
 --weights inputs/yolov8n.pt --images inputs/coco128/images/train2017 \
 --data inputs/val/data.yaml --out outputs/mapper_static_seed1 --order-seed 20261228 --threads 2
python -m mcaq_yolo.scripts.train_mapper_static_cpu \
 --weights inputs/yolov8n.pt --images inputs/coco128/images/train2017 \
 --data inputs/val/data.yaml --out outputs/mapper_static_seed2 --order-seed 20261229 --threads 1
```

Each outputs plain `mapper.pt` state_dict and `training.json` (split IDs,
SHA256 for image files and input tensors, objective traces, per-epoch
precision distributions, checkpoint hash, frozen-state and gradient
proofs, development proxy and precision). Three focused regression tests
check the actual task objective's gradient, different policy/element
budget semantics and disjoint splits.

## Primary seed actual result

Seed 20261228 completed 640 optimizer steps in 268.81 seconds.
First task-only gradient L2 was 29.96281 before adding any budget gradients;
mapper maximum state change 0.062279. Detector, morphology, quantizer
buffers, and mapper BN buffers each changed by exactly zero. Static range
digest was unchanged during training. The final epoch task loss averaged
1.515115 (epoch1: 1.624622); final continuous policy/element means
4.249611/4.262236. The trajectory was nonmonotone.

The independent 32-image development probe, using newly calibrated
sequential ranges after fixed epoch8, produced task proxy 2.360608,
integer policy/element means 3.796712/3.809431, and counts
499 3-bit, 2,189 4-bit (all other widths zero). Its actual budget was
below 4; this is not an exactly budget-matched result versus Uniform4.

Checkpoint SHA256
`799badeb5bbc5d6a3f4fe89dd52a5406e54d59eb8129e4d38751c5de6b9a1bbd`.
The checkpoint can be loaded with `torch.load(path, map_location="cpu",
weights_only=True)`; verified 23 tensor entries.

Archived evidence: [checkpoint](evidence/mapper_static_third500/seed1_mapper.pt),
[compressed full machine-readable log](evidence/mapper_static_third500/seed1_training.json.gz),
[summary](evidence/mapper_static_third500/seed1_training_summary.json).
Recover the exact original log with
`gzip -dc docs/evidence/mapper_static_third500/seed1_training.json.gz > training.json`;
the summary contains its SHA256 and compressed SHA256. Round-trip
decompression was verified byte-for-byte.

## Secondary seed actual result

Seed 20261229 completed 640 optimizer steps in 392.67 seconds. Task-only
gradient L2 was 121.69484; mapper maximum state change 0.04972928.
Detector, morphology, frozen quantizer buffers, and mapper BN buffers
each had zero maximum change, and the static training range digest
remained unchanged. The final epoch task loss averaged 1.702841
(epoch1: 1.686681) with no monotonic improvement; final continuous
policy/element mean 4.233075/4.243671.

On the independently recalibrated development probe, task proxy
1.218620, integer policy/element means 4.231608/4.255301, histogram
180 3-bit, 1,607 4-bit and 901 5-bit (zero other widths). This budget
is above 4 and differs from primary seed; thus comparing their AP at a
fixed budget requires caution. Both use identical data selection and
model seed, but the second used one CPU thread versus primary using two:
their initial static range digests differed due to the numerical
environment, so reproducibility across the runs is not a pure
order-only intervention. No selection between seeds was made.

Checkpoint SHA256
`ddeed0e45f816ae0c209df3e1c3a17ef01d7cf7d8acd1d4e147927d43eef92b3`.

Archived evidence: [checkpoint](evidence/mapper_static_third500/seed2_mapper.pt),
[compressed complete log](evidence/mapper_static_third500/seed2_training.json.gz),
[summary](evidence/mapper_static_third500/seed2_training_summary.json).
As for seed1, CPU load and exact gzip roundtrip were verified.
