# Precision-gradient and learnability audit (CPU, no held-out data)

This diagnostic does not train, change the reference implementation, or access
any holdout image or label. It characterizes the existing differentiable
fractional-bit quantizer, the monotonic scalar mapper, and one fixed
training-image teacher-matching gradient. It is not a claim of converged QAT
or improved detection accuracy.

## Local fractional precision derivative

For a fixed feature x and fixed affine calibration range, the repository
fractionally interpolates dequantized values at adjacent integer bit widths:

```
k = floor(b), t = b-k
Q(b,x) = (1-t) Q(k,x) + t Q(k+1,x)
dQ/db = Q(k+1,x) - Q(k,x)
```

Within an open bit interval, the integer quantizers do not depend on b.
Thus the derivative above is exact for this *relaxed* precision objective.
It is distinct from the STE for the rounding operation with respect to x.
The inference path rounds the bit allocation and uses only an integer
quantizer: its objective is piecewise constant in b and has no ordinary
precision derivative away from its boundaries.

The audit creates a 2×4 feature, four tiles, frozen signed affine min/max
−1 and +1.4, and fractional widths [2.35, 3.8, 4.25, 7.2]. For the local
task proxy `mean((Q(b,x)-x)^2)`, it directly computes the analytic
gradient using Qceil−Qfloor, evaluates autograd, and independently checks
the scalar objective by centered finite differences (epsilon .001 bit).

| Tile width | Analytic derivative | Autograd derivative | Central finite difference |
|---:|---:|---:|---:|
| 2.35 | +0.000285712304 | +0.000285712187 | +0.000285683200 |
| 3.80 | +0.000573877187 | +0.000573877245 | +0.000573694706 |
| 4.25 | −0.000327159680 | −0.000327159651 | −0.000327127025 |
| 7.20 | −0.000005509451 | −0.000005509406 | −0.000005587935 |

Max analytic/autograd absolute disagreement 1.16e−10; max finite-difference
disagreement 1.83e−7. The gradient is nonzero, and signs differ across tiles.
It is not safe to assume raising precision always improves this relaxed
loss: nested affine grids are not guaranteed and fractional mixtures can
occasionally reconstruct better than either adjacent endpoint.

Boundary controls:

- At exactly b=4, with `mean(Q(b,x)^2)`, the chosen derivative is
  0.01135482, right finite difference 0.01135468, left 0.00455976.
  The floor operation selects the right interval; derivative need not be
  continuous at integer knots. There is no unique two-sided derivative here.
- At b=8, the ceiling and floor quantizers are the same (8-bit cap), so
  direct task derivative is zero; budget derivative of `(mean(b)-4)^2`
  at b=8 is +8. This is consistent with an upper-saturated starting state
  being dependent on the budget loss and a non-vanishing mapper Jacobian.
- At a tied adjacent quantizer output (zero input exactly represented at both
  widths), the precision task gradient is zero, even with fractional b.
- At precision continuation progress r=0, `b_t=(1-r)8+r*b`,
  db_t/db=0, so no precision-gradient update can flow through that path even
  if its hypothetical budget target were 4. Paper warmup uses target 8.
  Positive r scales the precision gradient by r.

## Scalar mapper and its constraint

The mapper consumes one scalar morphology complexity and its deterministic
transforms C² and log(1+C). In frozen BN eval mode, nonnegative linear
weights and nonnegative BN affine gains plus monotone ReLU/sigmoid produce
a nondecreasing function b(C). This is an intentional modeling restriction,
not a missing autograd edge. BatchNorm in training mode depends on other
tiles in the batch; monotonicity across independently evaluated batches
is not implied by this argument. Here all BN statistics remain frozen as
in the parent mapper-only experiment.

We measured the unshifted seed-42 standalone mapper curve across C∈[0,1]:
continuous min/max 7.9354/7.99997, integer rounded width 8 only;
mean db/dC 0.06584. Shifting only the final bias by −8.58814 using a single
synthetic criterion b(C=.5)=4 yielded continuous range 2.1010–7.8515,
integer widths 2–8 on this *synthetic curve*, and mean db/dC 5.70343.
This verifies saturation of the original curve and a much more responsive
monotone curve after centering. It does not imply the real feature
complexity distribution occupies all those widths.

Two equal-complexity tiles both map to approximately 4.00000 in the
synthetic test. Therefore the same fixed scalar C must share essentially
the same precision and the same mapper Jacobian even if its local feature
quantization error or its detector sensitivity differs. Their task gradients
can be opposed, causing cancellation during mapper training. A shared
monotonic mapping also cannot freely allocate higher bits to a less complex
tile than a more complex one when task sensitivity demands it. Nonzero task
gradients show the current policy can learn within its restrictions; they
do not prove the constrained policy can reach an optimal placement.
Relieving that modeling restriction would be a separate algorithm change.

## Real-image probe: only training data, no optimizer

Use the same pretrained YOLOv8n checkpoint, seed 42, first 16 numeric COCO128
train2017 IDs (not heldout), frozen detector/morphology/BN, no smooth gate.
Each image is Ultralytics LetterBox 640 RGB normalized FP32; labels are not
loaded. The single diagnostic probe is the predeclared first calibration
image ID 9. Both arms share the *same fixed original EMA range vectors* from
the unshifted calibration, to isolate mapper bias initialization instead
of confounding range differences. Bias centering uses the calibration-only
rounded policy mean, with delta −9.39656496; calibrated mean 3.99967448.
The probe compares raw Detect-head teacher MSE (KD), unweighted squared
budget loss to target 4, parameter norm and cosine, separately, with no
optimizer update.

| Probe initialization | Fractional mean bits | KD | (mean−4)² | Mapper-only KD gradient L2 | Mapper-only budget gradient L2 | 10×budget norm / KD norm | Gradient cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unshifted | 7.999223 | 0.000299781 | 15.993787 | 0.000005802 | 0.134213 | 231,324 | +0.9999991 |
| Bias centered | 4.302472 | 0.04105953 | 0.0914891 | 3.170974 | 18.418126 | 58.0835 | −0.9999810 |

All 84 tile KD gradients were nonzero in both runs. After bias centering
C3/C4/C5 KD tile gradient L2 values were .01708/.01987/.00265; respective
budget tile L2 values .02521/.05041/.10082. Each level's budget is weighted
equally; because C5 has only four tiles, its per-tile budget coefficient is
higher than C3's 64 tiles. This is a consequence of the equal-level
policy objective, not a tile-size bug.

The shift substantially unlocks direct KD signal. At the same time the
previous pilot's fixed budget coefficient 10 makes its weighted gradient
approximately 58 times larger than the KD gradient after shifting on this
one image; the two parameter vectors oppose almost perfectly. This provides
a concrete mechanism by which training can move the global budget while
failing to improve accuracy/placement. It does not establish typical gradient
alignment over an epoch, or validate any alternative loss weight. To make
a task-sensitive claim, monitor gradient norms/cosine across a declared
training set, choose any loss scaling using training/calibration criteria,
then evaluate only once on a truly untouched holdout. A bias-shift or loss
weight change is an optional experiment, not reproduction of original PPE QAT.

## Reproduction

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m mcaq_yolo.scripts.precision_gradient_audit \
 --weights inputs/yolov8n.pt --images inputs/coco128/images/train2017 \
 --out outputs/precision_gradient_audit/results.json
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q \
 mcaq_yolo/tests/test_precision_gradient_audit.py
```

Two focused CPU tests passed. [Raw evidence](evidence/precision_gradient_audit/results.json)
includes analytic/autograd/finite difference vectors, exact gradient norms,
per-level tile gradients, mapper curves, calibration IDs, model and
preprocessed probe checksums. No GPU/native integer path, weight QAT,
holdout AP, or detector performance conclusion is established by this audit.
