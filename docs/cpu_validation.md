# What the CPU evidence can establish

This branch tests the mechanics of seed-paired comparisons and map reuse. It
does **not** supply the CSE images, ten original seed runs, trained deployment
weights, TensorRT engine, or workstation power measurements. The paper's results
below are reference points, not outputs of this repository run.

Start with the [six-run CPU experiment and seed-level measurements](cpu_mini_results.md),
[paired statistics usage](controlled_experiments.md#paired-seed-inference), or the
[same-input timing benchmark and raw latencies](benchmarks/map_reuse.md).

| arXiv v3 reference | What would be needed to reproduce it |
| --- | --- |
| [Table V](https://arxiv.org/html/2511.12976v3#S5.T5) | The full system and each conditional removal on the same CSE split, ten paired seeds, identical metric and BH correction across the declared contrasts. An adaptive-vs-uniform toy experiment is not one of those rows. Equal target bits alone do not establish equal achieved precision. |
| [Table VI](https://arxiv.org/html/2511.12976v3#S5.T6) | Same prepared inputs, calibrated weights, backend and device across timing modes; online includes map construction, precomputed reuses maps only for the identical inputs. A CPU forward measurement is neither TensorRT deployment FPS nor end-to-end pipeline latency. |
| [Appendix F](https://arxiv.org/html/2511.12976v3#A6) | Ten paired seeds, 300 epochs, 640×640, batch 16, target four bits at epoch 50; compare actual optimizer, initialization, augmentation, and split too. Short CPU runs exercise the pipeline, not this protocol. |
| [Appendix G](https://arxiv.org/html/2511.12976v3#A7) | RTX PRO 6000 Blackwell, batch one, 100 warm-ups then 500 timed images in each of five sessions; sample NVML power every 10 ms, subtract idle power, integrate over the synchronized timed interval and divide by image count. No GPU energy is inferred from CPU wall time. |
