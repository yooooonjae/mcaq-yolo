"""Measure true same-input map replay vs online feature-map construction.

This is a reference PyTorch forward-only microbenchmark, not a streaming
cache, independent-image throughput, or the paper's native low-bit engine.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from mcaq_yolo.core.quantization import HAS_CUDA
from mcaq_yolo.models.mcaq_yolo import MCAQYOLO


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _timed(fn, device):
    _synchronize(device)
    start = time.perf_counter_ns()
    result = fn()
    _synchronize(device)
    return result, (time.perf_counter_ns() - start) / 1e6


def summarize_ms(samples):
    """Keep raw latencies and use the linear-interpolated sample percentile."""
    if not samples or any(not math.isfinite(x) or x <= 0 for x in samples):
        raise ValueError("latency samples must be positive and finite")
    return {
        "samples_ms": list(samples),
        "mean_ms": statistics.mean(samples),
        "median_ms": statistics.median(samples),
        "p95_ms": float(np.percentile(samples, 95)),
        "min_ms": min(samples),
        "max_ms": max(samples),
    }


def _prediction_tensor(output):
    prediction = output[0] if isinstance(output, (tuple, list)) else output
    if not torch.is_tensor(prediction):
        raise TypeError("expected an eval-mode detector prediction tensor")
    return prediction


@torch.no_grad()
def benchmark(*, size=128, batch_size=1, calibration_images=4, seed=0,
              iterations=30, warmup=5, threads=1, device="cpu"):
    if (size < 64 or size % 32 or batch_size < 1 or calibration_images < 1
            or iterations < 2 or warmup < 1 or threads < 1 or seed < 0):
        raise ValueError("size must be >=64 and divisible by 32; positive "
                         "batch/calibration/warmup/threads, nonnegative seed "
                         "and >=2 iterations required")
    dev = torch.device(device)
    if dev.type not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda[:index]")
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        torch.manual_seed(seed)
        gen = torch.Generator(device="cpu").manual_seed(seed + 1)
        calibration = torch.rand(calibration_images, 3, size, size, generator=gen)
        heldout = torch.rand(batch_size, 3, size, size, generator=gen)
        digest = hashlib.sha256(heldout.contiguous().numpy().tobytes()).hexdigest()
        x = heldout.to(dev)
        model = MCAQYOLO(model_name="yolov8n.yaml", pretrained=False,
                         device=str(dev)).eval()
        calibrated, calibration_ms = _timed(
            lambda: model.calibrate(
                calibration.split(batch_size), num_images=calibration_images),
            dev,
        )
        if calibrated != calibration_images or not all(
                bool(q.stats_frozen) for q in model.quantizers.values()):
            raise RuntimeError("calibration did not freeze all expected statistics")

        def online():
            return model(x, return_aux=False, temperature=1.0)

        # Measure per-input preparation, including its full online forward.
        # Warm this path as well before recording preparation cost.
        for _ in range(warmup):
            model.precompute_bit_maps(x)
        maps, preparation_ms = _timed(lambda: model.precompute_bit_maps(x), dev)

        def replay():
            return model(x, return_aux=False, temperature=1.0,
                         precomputed_bit_maps=maps)

        # Verify round-trip parity AND the morphology-skipping contract before
        # measuring. Non-finite predictions are not valid equality evidence.
        online_raw, online_aux = model(x, temperature=1.0, return_aux=True)
        replay_raw, replay_aux = model(x, temperature=1.0, return_aux=True,
                                       precomputed_bit_maps=maps)
        expected = _prediction_tensor(online_raw)
        actual = _prediction_tensor(replay_raw)
        if not (torch.isfinite(expected).all() and torch.isfinite(actual).all()):
            raise RuntimeError("non-finite predictions: benchmark invalid")
        torch.testing.assert_close(expected, actual, atol=1e-6, rtol=1e-5)
        if not (len(maps) == len(online_aux["bit_map"]) ==
                len(replay_aux["bit_map"]) == len(model.backbone_out_indices)):
            raise RuntimeError("missing expected backbone-level bit maps")
        for lhs, rhs, original in zip(online_aux["bit_map"], replay_aux["bit_map"], maps):
            torch.testing.assert_close(lhs, rhs, atol=0, rtol=0)
            torch.testing.assert_close(lhs, original, atol=0, rtol=0)
        if not all(item is None for item in replay_aux["complexity_map"]):
            raise RuntimeError("precomputed path did not skip morphology")

        max_abs_delta = float((expected - actual).abs().max().item())
        for _ in range(warmup):
            online()
            replay()
        samples = {"online": [], "replay": []}
        # Alternate the ordering to mitigate monotonic timing drift.
        for i in range(iterations):
            order = (("online", online), ("replay", replay))
            for name, fn in (order if i % 2 == 0 else order[::-1]):
                _, elapsed = _timed(fn, dev)
                samples[name].append(elapsed)

        online_stats = summarize_ms(samples["online"])
        replay_stats = summarize_ms(samples["replay"])
        online_mean = online_stats["mean_ms"]
        replay_mean = replay_stats["mean_ms"]
        savings = online_mean - replay_mean
        props = torch.cuda.get_device_properties(dev) if dev.type == "cuda" else None

        return {
            "schema": "mcaq/map-reuse-benchmark/v1",
            "scope": "synthetic_same_input_reference_pytorch_forward_only",
            "model": "yolov8n.yaml random initialization; no checkpoint/no accuracy claim",
            "device": str(dev),
            "device_name": props.name if props else platform.processor() or platform.machine(),
            "cpu_threads": threads,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": str(torch.__version__),
            "ultralytics": importlib.metadata.version("ultralytics"),
            "cuda_runtime": torch.version.cuda,
            "cuda_extension_importable": bool(HAS_CUDA),
            "morphology_backend": model.complexity_analyzer.metric_backend,
            "morphology_backend_note": "'gpu' denotes vectorized torch operators; CPU tensors run on CPU",
            "seed_model": seed,
            "seed_inputs": seed + 1,
            "input_distribution": "independent torch.rand float32 [0,1) synthetic tensors",
            "input_sha256": digest,
            "input_shape": list(x.shape),
            "calibration_images": calibrated,
            "calibration_ms": calibration_ms,
            "grid_sizes": list(model.feature_grid_sizes),
            "warmup_iterations_per_path": warmup,
            "timed_iterations_per_path": iterations,
            "timing_boundary": "perf_counter_ns host wall clock; synchronize requested CUDA device before and after every timed call; exclude decode/transfer/NMS",
            "online": online_stats,
            "precomputed_same_input": replay_stats,
            "map_preparation_ms_one_full_online_forward": preparation_ms,
            "map_bytes_resident_uncompressed": sum(m.numel() * m.element_size() for m in maps),
            "prediction_shape": list(expected.shape),
            "prediction_max_abs_difference": max_abs_delta,
            "exact_bit_map_parity": True,
            "online_to_replay_mean_speedup": online_mean / replay_mean,
            "repeated_replay_break_even_count_estimate": (
                math.ceil(preparation_ms / savings) if savings > 0 else None
            ),
            "limitations": [
                "One resident batch repeated with exact maps; not novel-image cache hit rate or streaming FPS.",
                "Map preparation includes full online forward; break-even assumes only subsequent predictions count.",
                "Synthetic untrained model; no CSE accuracy or paper Table VI reproduction.",
                "PyTorch fake-quant/QDQ detector; no native INT4 convolution, TensorRT, energy or NVML measurement.",
            ],
        }
    finally:
        torch.set_num_threads(previous_threads)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg, default in (("size", 128), ("batch-size", 1), ("calibration-images", 4),
                         ("seed", 0), ("iterations", 30), ("warmup", 5), ("threads", 1)):
        parser.add_argument(f"--{arg}", type=int, default=default)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args(argv))
    output = args.pop("output")
    try:
        result = benchmark(**args)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
