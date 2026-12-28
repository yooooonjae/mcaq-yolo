import json

import pytest
import torch

from mcaq_yolo.scripts.benchmark_map_reuse import benchmark, main, summarize_ms


def test_latency_summary_retains_samples_and_interpolates_percentile():
    summary = summarize_ms([1.0, 2.0, 3.0, 4.0])
    assert summary["samples_ms"] == [1.0, 2.0, 3.0, 4.0]
    assert summary["median_ms"] == 2.5
    assert summary["p95_ms"] == pytest.approx(3.85)
    with pytest.raises(ValueError):
        summarize_ms([float("nan")])


@pytest.mark.parametrize("kwargs", [{"size": 65}, {"iterations": 1}, {"device": "meta"}])
def test_benchmark_rejects_invalid_protocol(kwargs):
    with pytest.raises(ValueError):
        benchmark(**kwargs)


def test_cpu_benchmark_cli_verifies_parity_and_preserves_measurements(tmp_path):
    output = tmp_path / "map-reuse.json"
    main(["--size", "64", "--iterations", "2", "--warmup", "1",
          "--calibration-images", "1", "--output", str(output)])
    result = json.loads(output.read_text())
    assert result["device"] == "cpu"
    assert result["exact_bit_map_parity"]
    assert result["prediction_max_abs_difference"] < 1e-6
    assert result["map_preparation_ms_one_full_online_forward"] > 0
    assert result["calibration_images"] == 1
    assert len(result["input_sha256"]) == 64
    for key in ("online", "precomputed_same_input"):
        assert len(result[key]["samples_ms"]) == 2
        assert all(value > 0 for value in result[key]["samples_ms"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
def test_cuda_benchmark_synchronizes_and_checks_parity():
    result = benchmark(size=64, iterations=2, warmup=1,
                       calibration_images=1, device="cuda")
    assert result["device"] == "cuda"
    assert result["exact_bit_map_parity"]
    assert result["prediction_max_abs_difference"] < 1e-6
