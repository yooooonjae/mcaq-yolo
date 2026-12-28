# A8 accuracy-loss audit (CPU, 64 fixed COCO val2017 images)

This is a diagnostic of the unexpectedly large loss reported in the prior
pretrained experiments, **not** a new trained or native integer model.
All arms use the same YOLOv8n checkpoint and first 64 COCO val2017 images,
identical 640 square inputs, confidence/NMS, and official pycocotools AP
protocol as [the prior experiment](pretrained_cpu.md). Every audit mode
had the same input digest as the earlier run, and the reproduced FP32 and
exact repository A8 AP values were numerically identical to the earlier run.
Only the same first 16 COCO128 train2017 images are used for static
range calibration; their IDs are disjoint from the evaluation IDs.
No detector weights are updated, and no held-out images or labels are used to fit static observer ranges.
The dynamic controls derive ranges from each inference input's features
without labels; these are diagnostic oracles, not static deployment controls.

## Controlled interventions and results

W8 means **only** the 64 Conv2d kernels (3,146,176 elements) were affinely
quantized/dequantized to 8-bit levels per output channel; biases, other weights,
activations, and compute remain FP32. A8 means **only** the three
C3/C4/C5 output activation taps (model layers 4, 6, 9) were uniformly
affinely QDQ'd at 8-bit levels, with all weights and compute FP32.
No mask or soft gate, no spatial allocation variation, no GPU.
Independent audit hooks bypass morphology only for redundant uniform maps.
For the exact repository arm the actual MCAQ wrapper and its own calibration
are called; quantizer output hooks observe and do not change its outputs.

| Arm | AP50 (%) | AP50:95 (%) | AP50:95 minus FP32 (pp) |
|---|---:|---:|---:|
| FP32 | 60.56767 | 45.22353 | 0 |
| W8-only, per output channel | 60.57497 | 44.74358 | -0.47995 |
| A8 exact repository EMA | 51.29763 | 39.27602 | -5.94751 |
| A8 EMA, use running scale during calibration | 51.33303 | 39.31144 | -5.91209 |
| A8 EMA, running scale + reverse calibration order | 50.41466 | 37.82864 | -7.39489 |
| A8 frozen per-channel extrema envelope | 58.23408 | 43.68163 | -1.54190 |
| A8 dynamic per-image/per-channel min/max | 60.54852 | 45.39370 | +0.17017 |
| A8 dynamic per-image/per-tensor min/max | 60.85121 | 44.86929 | -0.35424 |

The W8-only relative weight RMSE = 0.64038%; the isolated A8 loss is
not a consequence of weight quantization at all. The global/per-tensor
dynamic arm has slightly higher local QDQ error than per-channel, but nearly
restores full precision performance as well, so global scales are not the
cause of the original loss (the actual repository uses per-channel scales).
Static envelope improves over original A8 by +6.93645 AP50 and +4.40561
AP50:95 points while retaining frozen scale vectors. Dynamic per-channel
improves by +9.25089 and +6.11768 points respectively. On 64 images, its
+0.17-point AP50:95 difference versus FP32 is not evidence of superiority.

## Layer-local error audit

For each actual activation input x to the QDQ operation and output y, calculate
the signed affine representable bounds l=(-128-z)s and u=(127-z)s. Let c =
x-clip(x,l,u) and r=clip(x,l,u)-y. Pooled sums satisfy SSE(x-y)=sum(c²)+sum(r²)+
2sum(c*r). Relative RMSE is sqrt(SSE/sum(x²)), and clipping share is
sum(c²)/SSE. Each error is local to that arm's actual feature distribution,
rather than a comparison with FP32 features which would include upstream error.
Marginal clipping **count** includes very small boundary violations caused by
zero-point rounding and exact repeated activation minima; use clipping
**energy** to measure severity, not count alone.

| Arm | Level | Elements outside bounds (%) | Relative local RMSE (%) | Squared error due to clipping (%) |
|---|---|---:|---:|---:|
| Exact repo EMA | C3 | 2.27771 | 2.41194 | 90.66240 |
| Exact repo EMA | C4 | 4.70267 | 9.33650 | 99.39825 |
| Exact repo EMA | C5 | 6.72707 | 46.73671 | 99.99352 |
| Frozen envelope | C3 | 2.96221 | 1.03886 | 18.16828 |
| Frozen envelope | C4 | 4.65592 | 2.07731 | 71.47722 |
| Frozen envelope | C5 | 4.48466 | 20.10675 | 99.76643 |
| Dynamic channel | C3 | 2.75039 | 0.75120 | 2.45196 |
| Dynamic channel | C4 | 3.50827 | 0.77339 | 3.10449 |
| Dynamic channel | C5 | 2.08907 | 0.43381 | 2.30030 |

The final tap is the dominant local failure: approximately 46.7% normalized
error, virtually all clipping, drops to 0.434% with an adaptive input-specific
range. The interventions support a **range calibration problem**, not an
intrinsic 8-bit resolution limit. They do not assign the entire AP loss to C5
alone, since earlier taps affect later distributions, and C5 was not ablated
in isolation.

## Source-code audit

The original min/max quantizer already includes zero when determining the
signed affine range, computes independent per-channel ranges at each level, and
uses 255 intervals (256 signed integer codes). No zero-point or interval
calculation bug is identified in this CPU path.

The reference observer initializes min/max directly from the first calibration
batch, then EMA-updates with momentum 0.99. With 16 batch-one images the first
range contributes 0.99^15 = **86.0058%** of the final EMA, so reference ranges
are heavily order-dependent. Reversing the same 16 calibration images in the
independent running-scale EMA variant reduced AP50:95 another 1.4828 points
relative to its forward-order variant.

There is also a semantic discrepancy during calibration:
`MCAQYOLO.calibrate()` calls `eval()` and passes the explicit
`training=True` flag to the quantizers, which causes EMA updates.
However, `_calibrate_minmax()` chooses running ranges only when the module's
own `self.training` is true or `stats_frozen` is true. The wrapper remains in
eval mode and the stats are not frozen until after the calibration pass.
Consequently, the downstream features used to collect the EMA are generated
with instantaneous per-image ranges during collection, not the accumulated
EMA ranges. The minimal focused regression test characterizes this behavior.
The independent running-scale EMA intervention differs slightly in later
range values; it recovers only +0.0354 AP50:95 points, so this semantic issue
alone does **not** explain the huge loss. The small, first-sample-dominated
static calibration range is the central issue in this experiment. Both the
original method and optional diagnostic reference remain unchanged.

The frozen envelope variant accumulates the minimum and maximum across the
same training-image calibration prefix, uses that evolving range in each
calibrating forward, then freezes it. It is a transparent candidate to evaluate
with a separately declared training-only criterion. It is not selected
on held-out AP for use in the 500-image extension.

## Reproduction and evidence

Use the same frozen Linux CPU environment, checkpoint SHA256 and input
preparation as [the pretrained experiment](pretrained_cpu.md):

```bash
python -m mcaq_yolo.scripts.activation_audit \
 --weights inputs/yolov8n.pt --val inputs/val \
 --calibration-images inputs/coco128/images/train2017 \
 --out outputs/activation_audit --threads 2
python -m pytest -q mcaq_yolo/tests/test_activation_audit.py
```

Three focused tests passed, including uniform operator equivalence,
SSE decomposition, extrema envelope, and the explicit training-flag
semantics. The run reports all eight modes, ranges for every channel,
calibration/validation IDs, model/annotation hashes and per-arm wall seconds.
Measured audit runtime for seven independent arms was 116.4 sec summed;
exact repo arm another 43.54 sec; shared machine concurrency means these are
not inference benchmarks.

- [Measured results and layer error/range summaries](evidence/activation_audit/results.json)
- [All fixed calibration range vectors](evidence/activation_audit/ranges.json.gz)
  (gzip-compressed JSON; decompressed byte hash accompanies results).

The public 64-image COCO slice is a diagnostic subset and overlaps the first
500-image evaluation selection. Do not tune the chosen observer based on this
holdout and then report the overlapping 500-image result as untouched.
No native integer inference, speedup, compression ratio, trained MCAQ accuracy,
paper PPE result, or generalization conclusion follows from this isolated test.
