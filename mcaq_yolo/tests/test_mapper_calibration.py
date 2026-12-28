import pytest
import torch

from mcaq_yolo.scripts.mapper_calibration import fit_bias, summarize


def test_bias_fit_preserves_order_and_targets_equal_level_budget():
    levels={"3":torch.linspace(5.,7.,64),"5":torch.linspace(5.,7.,16),"8":torch.linspace(5.,7.,4)}
    bias, mean = fit_bias(levels,4.)
    assert bias < 0 and abs(mean-4) < .1
    after = {k: v+bias for k,v in levels.items()}
    for k in levels:
        assert torch.equal(levels[k].argsort(),after[k].argsort())
    assert summarize(levels)["3"]["rounded_histogram"][-1] == 64
    assert summarize(after)["3"]["rounded_histogram"][-1] == 0


def test_nonfinite_logits_are_rejected():
    with pytest.raises(ValueError):
        fit_bias({"3":torch.tensor([float("nan")])})
