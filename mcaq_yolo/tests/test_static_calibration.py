import pytest
import torch
import torch.nn as nn
from mcaq_yolo.core.quantization import SpatialAdaptiveQuantization
from mcaq_yolo.scripts.static_calibration import calibrate_static_envelope, summarize_calibration


class Toy(nn.Module):
    def __init__(self, fail=False):
        super().__init__()
        self.backbone_out_indices=[4,6]
        self.quantizers=nn.ModuleDict({str(i):SpatialAdaptiveQuantization(smooth_transitions=False)
                                       for i in self.backbone_out_indices})
        self.fail=fail

    def forward(self,x,quantize=True):
        assert quantize
        bits=torch.full((x.shape[0],1,1),2.,device=x.device)
        a=self.quantizers["4"](x,bits,training=False)
        assert not self.fail
        return self.quantizers["6"]((a-.5).abs(),bits,training=False)


def test_static_calibration_observes_frozen_upstream_features_and_restores_mode():
    model=Toy().train()
    model.quantizers["6"].eval() # mixed mode should survive
    images=[torch.tensor([0.,.5]).view(1,1,1,2).repeat(1,3,1,1),
            torch.tensor([0.,1.]).view(1,1,1,2).repeat(1,3,1,1)]
    summary=calibrate_static_envelope(model,images)
    assert summary["input_images"]==2 and summary["backbone_passes"]==2
    assert model.training and model.quantizers["4"].training and not model.quantizers["6"].training
    lo_expected=torch.full((1,3,1,1),1/6.)
    torch.testing.assert_close(model.quantizers["6"].running_min,lo_expected)
    assert summary["range_vectors_sha256"]==summarize_calibration(model)["range_vectors_sha256"]
    assert summary['observed_quantizer_images_per_level']=={"4":2,"6":2}
    assert all(q.stats_frozen and q.num_batches_tracked==2 for q in model.quantizers.values())
    assert calibrate_static_envelope(model,images)["range_vectors_sha256"]==summary["range_vectors_sha256"]


def test_calibration_failure_clears_partial_ranges_and_hooks():
    model=Toy(fail=True)
    with pytest.raises(AssertionError):
        calibrate_static_envelope(model,[torch.zeros(1,3,1,2)])
    for q in model.quantizers.values():
        assert not q.stats_frozen and q.running_min is None
        assert not q._forward_pre_hooks
    with pytest.raises(ValueError):
        calibrate_static_envelope(model,[])


def test_range_buffers_can_be_reset_outside_outer_inference_context():
    with torch.inference_mode():
        model=Toy()
        calibrate_static_envelope(model,[torch.ones(1,3,1,2)])
    for q in model.quantizers.values():
        assert not q.running_min.is_inference()
        assert not q.stats_frozen.is_inference()
        q.reset_calibration()
