# Same-input map reuse timing

Run from the repository root, with the project dependencies installed:

```bash
python -m mcaq_yolo.scripts.benchmark_map_reuse \
  --device cpu --size 128 --threads 1 --batch-size 1 \
  --calibration-images 4 --seed 0 --warmup 5 --iterations 30 \
  --output outputs/map-reuse.json
```

The two timed paths are the **same** frozen, calibrated MCAQ-YOLO
detector and resident, normalized NCHW batch. The online path recomputes
feature morphology and bit maps; the precomputed path reuses exact maps
created on the same input, model and calibration. We explicitly verify
decoded raw prediction-tensor parity and exact bit-map parity before
measuring. No checkpoint or external data is downloaded; this run uses
randomly initialized YOLOv8n with default MCAQ grids and synthetic random
inputs. Four separate random images provide calibration. This is not a
trained detection evaluation.

Both paths include the model forward and quantize/dequantize operations.
Image decoding, preprocessing, host/device transfer, NMS, disk cache I/O,
map creation and calibration are outside replay timing; the latter two are
reported separately. Map preparation includes a full online forward. The
single preparation time approximates amortization over subsequent replay
calls, and does not count the preparation call as a returned prediction.
No speedup assertion is used in CI: load, warmup and hardware can affect
timings. Calls are warmed, then timed with an alternating order and a wall
clock, synchronizing the CUDA device before and after each measurement if
requested. JSON retains individual latency samples, p50 (median), p95
(linearly interpolated), means, calibration/preparation time, and input hash.

For a machine with CUDA, change to `--device cuda:0`; CUDA is not silently
replaced with CPU. A conditional test exercises actual CUDA parity and
synchronization when hardware is present. The extension import status is
not proof that a low-bit kernel was executed. Hardware power/energy and
NVML are intentionally not measured here. A future Table VI comparison
would need the real benchmark checkpoints/data, native deployment engine,
a representative novel-frame stream and an explicit streaming-cache hit
rate/accuracy protocol; energy would require a timestamped external/NVML
power logger aligned to the benchmark interval. None are inferred from this
reference CPU microbenchmark.

Specifically, [arXiv v3, Section V-F / Table VI and Appendix G](https://arxiv.org/html/2511.12976v3)
distinguish full deployment timing (including preprocessing and postprocessing)
from isolated component profiles. The reported 151 FPS is map-reuse deployment;
approximately 127 FPS is online deployment. These values are neither the
CPU reference path nor the timing boundary used here. Appendix G describes
10 ms NVML power sampling, batch size 1, 100 warmup iterations and 500
timed images in each of five sessions. To reproduce that energy protocol,
measure a baseline idle GPU power, then integrate time-aligned power above
that baseline during synchronized inference and divide by the number of
images. The same deployment mode must underlie the latency and energy
results. No host power or unverified device-energy estimate is substituted.

## Recorded CPU sample

See [the raw sample JSON](map_reuse_cpu_sample.json) for all 60 measured
forward latencies and metadata. The 128×128, batch-1, single-thread run
recorded online mean/median/p95 of 30.498/29.306/33.785 ms versus identical
input replay of 14.676/14.296/16.934 ms. The mean online/replay ratio was
2.078×; map preparation cost 28.190 ms. Raw prediction max absolute
difference was 0, and the three per-level integer maps were exactly equal.
These are sample CPU timings for this environment, not portable performance
guarantees or measurements at the paper's deployment settings.
