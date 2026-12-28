# Static-calibrated foreground-aware mapper training: third COCO cohort

This follows [PR #9](static_calibration_next500.md), which established that
sequential static per-channel ranges materially improve every evaluated
quantized arm on a separate 500-image cohort. It is a **frozen-detector,
label-free mapper-only optimization pilot**, not the paper's original
300-epoch detector/morphology/gate/mapper QAT experiment or actual low-bit
integer deployment.

## Predeclared split and training plan

Official COCO128 train2017 full set sorted by numeric image ID:
first 16 images range and label-free bias calibration; next **80 images**
mapper optimization; remaining 32 separate development-only checks.
No held-out labels, images or features influence any optimization, range fit,
checkpoint selection, or change in objective. The two training-order seeds
20261228 and 20261229 use the same 42 mapper/morphology initialization and
same batch-one image set; they are order-seed repetitions, not independently
initialized morphology networks. Eight epochs, 640 Adam steps per completed
run, fixed last checkpoint. See the training script's immutable configuration.
The foreground teacher takes 100 anchors with highest max class sigmoid
confidence, uses confidence-weighted DFL categorical KL and top-three
teacher class-logit squared error; background class error has weight .05.
Add 2 × squared equal-level bit-budget error plus 2 × squared
activation-element-weighted budget error relative to 4 bits. Detector,
morphology, mapper BN running statistics and sequential static ranges are
frozen during optimization; mapper BN affine parameters can learn.
Learned monotonicity constraints remain in place. At development/inference,
recalibrate static ranges on the same calibration 16 images for the final
mapper. No dev-based checkpoint selection.

Evaluation: predeclared COCO val2017 ranks **1001–1500** by ascending numeric
image ID. New cohort 500 verified images, 3,858 original GT annotations
including 52 crowd, 79 noncrowd classes. Both earlier 500 cohorts and all
128 COCO128 train images have zero image ID or file-byte SHA256 overlap
with the new 500; each new image hash is unique. All 1500 val image and
label file hashes match source manifests. This selection uses no images,
labels or predictions to decide ranking; rank comes from original metadata.
[Training/cal/dev split](evidence/mapper_static_third500/split_manifest.json),
[new cohort](evidence/mapper_static_third500/val_manifest.json),
[complete overlap audit](evidence/mapper_static_third500/disjointness.json).

All evaluated modes use prior fixed 640×640 square CPU FP32 inputs, same
COCO annotations and class-aware multi-label NMS protocol, gate off, same
disjoint 16 train calibration IDs, and sequential static per-channel min/max
envelope. Compare FP32, Uniform4, Uniform8, label-free bias only, preceding
96-step mapper, both completed fixed-last 640-step mappers, and each exact
per-image/per-layer histogram-preserving shuffle. No selecting the better
seed from test. Before any trained-heldout results existed, a primary-only
calibration rebudget was also prespecified: use the already trained mapper and fit
one additional final bias on calibration-only logits to target 4 rounded policy
bits, then refit sequential ranges; compare an exact-budget shuffled replay.
No trained parameters are otherwise changed. This distinguishes modest bit overspend
from potential placement gains, without modifying the fixed-last comparator. The primary order seed's paired COCO bootstrap comparisons
use the same image resample draws; 200 draws, seed 1729, percentile CIs,
conditional on fixed fitted models and held-out images, not uncertainty
over model training seeds.

## Reproduce

Use [the locked CPU environment](pretrained_cpu.md), original YOLOv8n
checkpoint, official COCO128, and prior mapper checkpoint from PR #7.
Prepare the new independent third cohort:
```bash
python -m mcaq_yolo.scripts.pretrained_coco_inputs \
 --archive inputs/coco2017labels.zip --output inputs/val500_third \
 --offset 1000 --count 500
# Input --data is class metadata from an earlier prepared dataset; no val
# images or labels enter the training loader.
python -m mcaq_yolo.scripts.train_mapper_static_cpu \
 --weights inputs/yolov8n.pt --images inputs/coco128/images/train2017 \
 --data inputs/val/data.yaml --out outputs/mapper_static_seed1 \
 --order-seed 20261228 --threads 2
python -m mcaq_yolo.scripts.train_mapper_static_cpu \
 --weights inputs/yolov8n.pt --images inputs/coco128/images/train2017 \
 --data inputs/val/data.yaml --out outputs/mapper_static_seed2 \
 --order-seed 20261229 --threads 1
```
Baseline and comparison modes (split into separate output dirs for concurrency
if desired):
```bash
python -m mcaq_yolo.scripts.pretrained_cpu \
 --weights inputs/yolov8n.pt --val inputs/val500_third \
 --calibration-images inputs/coco128/images/train2017 \
 --activation-calibration envelope --prior-mapper docs/evidence/mapper_training/mapper_state.pt \
 --mapper-calibration --modes direct_fp32 --save-predictions \
 --out outputs/third500_fp32
python -m mcaq_yolo.scripts.pretrained_cpu \
 --weights inputs/yolov8n.pt --val inputs/val500_third \
 --calibration-images inputs/coco128/images/train2017 \
 --activation-calibration envelope --prior-mapper docs/evidence/mapper_training/mapper_state.pt \
 --mapper-calibration --modes uniform4 uniform8 --save-predictions \
 --out outputs/third500_uniform
python -m mcaq_yolo.scripts.pretrained_cpu \
 --weights inputs/yolov8n.pt --val inputs/val500_third \
 --calibration-images inputs/coco128/images/train2017 \
 --activation-calibration envelope --prior-mapper docs/evidence/mapper_training/mapper_state.pt \
 --mapper-calibration --modes adaptive_bias_calibrated adaptive_prior --save-predictions \
 --out outputs/third500_prior
for seed in 1 2; do
  python -m mcaq_yolo.scripts.pretrained_cpu \
   --weights inputs/yolov8n.pt --val inputs/val500_third \
   --calibration-images inputs/coco128/images/train2017 \
   --activation-calibration envelope \
   --learned-mapper outputs/mapper_static_seed${seed}/mapper.pt \
   --modes adaptive_learned adaptive_learned_shuffled --save-predictions \
   --out outputs/third500_seed${seed}
done
python -m mcaq_yolo.scripts.pretrained_cpu \
 --weights inputs/yolov8n.pt --val inputs/val500_third \
 --calibration-images inputs/coco128/images/train2017 \
 --activation-calibration envelope --learned-mapper outputs/mapper_static_seed1/mapper.pt \
 --rebudget-trained --modes adaptive_learned_rebudgeted adaptive_learned_rebudgeted_shuffled \
 --save-predictions --out outputs/third500_primary_rebudgeted
python -m mcaq_yolo.scripts.compare_static_mapper_runs \
 --baselines outputs/third500_fp32/results.json outputs/third500_uniform/results.json outputs/third500_prior/results.json \
 --replicate outputs/third500_seed1/results.json outputs/mapper_static_seed1/training.json \
 --replicate outputs/third500_seed2/results.json outputs/mapper_static_seed2/training.json \
 --primary-rebudgeted outputs/third500_primary_rebudgeted/results.json \
 --manifests docs/evidence/mapper_500/val_manifest.json docs/evidence/static_calibration_next500/val_manifest.json inputs/val500_third/manifest.json \
 --split inputs/coco128/split_manifest_16_80_32.json \
 --prior-training docs/evidence/mapper_training/training.json \
 --out outputs/third500_comparison.json
```
Predictions are optionally saved locally for bootstrap only; each arm reports
their hash. To reproduce the primary paired shuffle interval:
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m mcaq_yolo.scripts.paired_coco_bootstrap \
 --annotations inputs/val500_third/instances_val2017.json \
 --pred-a outputs/third500_seed1/adaptive_learned_predictions.json \
 --pred-b outputs/third500_seed1/adaptive_learned_shuffled_predictions.json \
 --out outputs/bootstrap_shuffle.json --reps 200 --seed 1729
```
The primary minus other-arm contrasts change only `--pred-b` and the output
file. No raw images, detector weights, or prediction rows redistributed here.

## Precision-gradient verification

[Detailed audit](precision_gradient_audit.md) uses tiny frozen-range QDQ
features and one real **calibration-only** train2017 image (ID 9; old frozen
EMA ranges for that probe, not the new training experiment). Analytic
adjacent-bit interpolation derivative agrees with PyTorch autograd to
(1.16\times 10^{-10}) and with centered finite differences to
(1.83\times 10^{-7}). At exactly 8 bits the direct task derivative of
fractional QDQ is zero; tied adjacent QDQ values likewise give no direct
precision signal, while the separate budget loss still supplies gradient.
At a noninteger precision the task gradient can be nonzero. In the
real-image probe, uncentered average bits 7.99922 yielded KD mapper
gradient L2 5.8e-6; after calibration-only bias centering, mean 4.30247,
KD gradient L2 3.17097 and budget gradient L2 18.41813. The weighted
old budget gradient (weight 10) was about 58 times the task gradient,
nearly opposing it on that single image. This is an actual gradient
mechanism diagnostic, not evidence for every image or for the new objective.
Monotone scalar mapping also cannot choose distinct bit widths for
equal-complexity tiles with different task sensitivity. Saturation centering,
foreground-aware more targeted KD, and dual budget losses mitigate
optimization problems without changing the original mapping architecture;
they cannot remove that structural limitation.

See [full training setup and frozen state checks](mapper_static_cpu_training.md).
Full per-step training logs are compressed losslessly; unpack with
`gzip -dc docs/evidence/mapper_static_third500/seed1_training.json.gz > outputs/mapper_static_seed1/training.json`
(and analogous seed2), and copy the separate tiny `seedN_mapper.pt` file into the
run directory to repeat evaluation without rerunning training. Checkpoint
hashes are included in each log and summary.

## Completed training and third-cohort AP

The following metrics are original COCO annotations, not converted YOLO
evaluation scores. Both training order seeds finished all 640 optimization
steps. Seed1 used two CPU threads, seed2 one CPU thread to reduce contention.
The initial range digests differ numerically between runs, despite identical
image and tensor hashes and bias offsets; they are two training executions,
not a pure isolated order-seed contrast. Both were evaluated with two CPU
threads. Ranges stayed frozen **within** each training run.

| Training check | Order seed 20261228 | Order seed 20261229 |
|---|---:|---:|
| Optimization steps | 640 | 640 |
| Training + development wall s | 268.81 | 392.67 |
| Task-only mapper grad L2 on first step | 29.96281 | 121.69484 |
| Largest changed mapper parameter | 0.062279 | 0.049729 |
| Largest frozen detector/morphology/range/BN change | 0 | 0 |
| Epoch 1 foreground task loss | 1.62462 | 1.68668 |
| Epoch 8 foreground task loss | 1.51511 | 1.70284 |
| Epoch 8 continuous element bits | 4.26224 | 4.24367 |
| Dev rounded element bits (32 images, recalibrated) | 3.80943 | 4.25530 |

Neither loss trajectory is monotonic. The actual integer budgets differ
substantially from continuous training means; final rounded inference is
not a hard 4-bit constraint. Both optimizations demonstrably received task
gradient and changed only mapper trainable parameters/affines.

| Arm | AP50 (%) | AP50:95 (%) | Policy bits | Element bits |
|---|---:|---:|---:|---:|
| FP32 direct | 56.6451 | 41.5728 | FP32 | FP32 |
| Uniform4 | 52.6818 | 38.4518 | 4.00000 | 4.00000 |
| Uniform8 | 55.3291 | 40.4994 | 8.00000 | 8.00000 |
| Bias-only | 52.5498 | 38.2799 | 3.91481 | 3.92664 |
| Prior 96-step learned | 52.8245 | 38.4625 | 3.95134 | 3.96709 |
| New order seed1 | 51.9992 | 38.0865 | 3.79360 | 3.80211 |
| Exact seed1 shuffled | 51.2375 | 37.4639 | 3.79360 | 3.80211 |
| Seed1 calibration-only rebudget | 52.8475 | 38.5851 | 3.91915 | 3.93239 |
| Exact rebudgeted seed1 shuffled | 52.1149 | 38.0773 | 3.91915 | 3.93239 |
| New order seed2 | 53.0804 | 39.0967 | 4.21536 | 4.23273 |
| Exact seed2 shuffled | 53.3482 | 38.9669 | 4.21536 | 4.23273 |

Exactly 42,000 activation tiles per quantized arm; three learned/shuffle
pairs share the same tile multiset per image per level and matching static
range vector digest. Their aggregate counts:

| Arm | 3-bit | 4-bit | 5-bit |
|---|---:|---:|---:|
| Bias-only | 5,010 | 34,809 | 2,181 |
| Prior learned | 4,691 | 33,632 | 3,677 |
| Seed1 learned and shuffle | 8,120 | 33,880 | 0 |
| Seed1 rebudget and shuffle | 4,588 | 35,369 | 2,043 |
| Seed2 learned and shuffle | 3,194 | 25,350 | 13,456 |

No 2/6/7/8-bit tiles occurred among adaptive arms. Uniform4/8 are constant
width. The primary rebudget used offset **+0.233425** to its existing final
linear bias, fit on original 16 calibration images, giving exactly 4.0
rounded policy mean on those fixed calibration logits. Its actual held-out
3.93239 element mean remains evidence, not a guaranteed hard bit constraint.

Primary without rebudget trails Uniform4 at a lower mean bit budget.
Secondary has +0.645 AP50:95 points over Uniform4 but spends 4.23273 bits,
so cannot be called an exact-budget improvement. The primary's rebudgeted
endpoint has +0.1332 AP50:95 and +0.1657 AP50 points compared with Uniform4
while spending less precision, and +0.1225 AP50:95 vs the older mapper.
These are tiny **point estimates**, not established improvements. Primary
rebudgeted has +0.5078 AP50:95 points vs its exactly matched shuffle.
Unmodified seed2 learned placement AP50 is worse (−0.2678 pp) and AP50:95
slightly better (+0.1297 pp) than its shuffle. A reliable placement gain
across executions is therefore not established.

All 11 mode results completed; exact tensor input digests, train/cal/dev
and prior/new val image identities and hashes, mapper checkpoint hashes,
frozen training range digests and range/bit budgets for the exact shuffle
arms were verified by the integrity-checking comparison CLI. Total
per-arm elapsed time 1291.79 s (concurrent, not a throughput benchmark).

[Complete machine-readable results](evidence/mapper_static_third500/results.json).
Full local CPU suite: **189 passed, 7 CUDA-gated skips**.

## Paired whole-image bootstrap (200 shared draws)

The cached per-image COCO matching reproduces the full original COCOeval
point AP exactly (absolute tolerance 1e−12) before drawing samples.
Each draw resamples 500 images with replacement, preserves COCOeval's
score sorting and per-image matching, and uses the same draw indices for
both models. All six raw JSONs' annotation/prediction hashes, exact point
differences and identical draw-index hash were cross-checked against the
completed evaluation arms.

| Primary contrast | ΔAP50 (pp) | Nominal 95% percentile interval | ΔAP50:95 (pp) | Nominal 95% percentile interval |
|---|---:|---:|---:|---:|
| Learned − exact shuffle | +0.762 | [−0.548, +1.472] | +0.623 | [−0.362, +1.223] |
| Learned − Uniform4 | −0.683 | [−2.107, +0.040] | −0.365 | [−1.695, +0.213] |
| Learned − bias-only | −0.551 | [−1.657, +0.391] | −0.193 | [−1.122, +0.592] |
| Learned − prior mapper | −0.825 | [−1.905, −0.027] | −0.376 | [−1.253, +0.527] |
| Rebudgeted − exact shuffle | +0.733 | [−0.761, +1.489] | +0.508 | [−0.721, +1.004] |
| Rebudgeted − Uniform4 | +0.166 | [−1.056, +0.660] | +0.133 | [−0.934, +0.537] |

All six AP50:95 intervals include zero and all primary superiority
contrasts are inconclusive. AP50 learned minus prior nominally excludes
zero on the negative side; twelve reported metric/contrast intervals
are unadjusted, so no multiplicity-adjusted significance claim is made.
The intervals condition on the particular fitted networks and image
cohort, not the variability of training replicates or all COCO datasets.
The observed primary placement gains and rebudgeted improvement over
Uniform4 are therefore small descriptive signals, not statistically
supported accuracy improvements.

Raw paired draws: [shuffle](evidence/mapper_static_third500/bootstrap_shuffle.json),
[Uniform4](evidence/mapper_static_third500/bootstrap_uniform4.json),
[bias-only](evidence/mapper_static_third500/bootstrap_bias.json),
[prior](evidence/mapper_static_third500/bootstrap_prior.json),
[rebudgeted shuffle](evidence/mapper_static_third500/bootstrap_rebudgeted_shuffle.json),
[rebudgeted Uniform4](evidence/mapper_static_third500/bootstrap_rebudgeted_uniform4.json).

**Overall:** the improved static calibration remains effective and the
task-gradient path is real, but this more extensive frozen detector,
foreground-aware optimization does not establish reliable MCAQ superiority.
The constraint remains a single monotone morphology score, a soft
training budget and an inference rounding gap. A full QAT comparison with
stage-wise controls, accurate deployment assumptions and independently
trained replicates would be needed to test the historical paper claims.
