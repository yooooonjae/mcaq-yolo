import torch
from mcaq_yolo.core.quantization import SpatialAdaptiveQuantization
from mcaq_yolo.scripts.activation_audit import ErrorAudit, update_envelope


def test_error_decomposition_and_dynamic_channel_qdq():
    q = SpatialAdaptiveQuantization(smooth_transitions=False, per_channel=True).eval()
    x = torch.tensor([[[[-3., 0.2, 2., 80.]], [[-5., -1., 1., 60.]]]])
    q.running_min = torch.tensor([-2., -4.]).reshape(1, 2, 1, 1)
    q.running_max = torch.tensor([2., 4.]).reshape(1, 2, 1, 1)
    q.freeze_calibration()
    s,z = q.get_calibration_params(x, 8)
    y = q.quantize_tensor(x,8,training=False)
    assert torch.equal(y,q(x,torch.full((1,1,1),8.),training=False))
    audit=ErrorAudit()
    audit.update(1,x,y,s,z)
    r=audit.result()["1"]
    assert 0 < r["clip_fraction"] < 1
    assert abs(r["error_ss"] - (r["clip_ss"] + r["round_ss"] + r["cross"])) < 1e-3
    q.reset_calibration()
    s,z = q.get_calibration_params(x,8)
    y = q.quantize_tensor(x,8,training=False)
    assert torch.equal(y,q(x,torch.full((1,1,1),8.),training=False))


def test_envelope_retain_previous_extrema():
    q=SpatialAdaptiveQuantization(smooth_transitions=False, per_channel=True)
    x=torch.tensor([[[[-1.,2.]],[[3.,4.]]]])
    y=torch.tensor([[[[-3.,1.]],[[2.,9.]]]])
    update_envelope(q,x)
    update_envelope(q,y)
    assert q.running_min.flatten().tolist()==[-3.,2.]
    assert q.running_max.flatten().tolist()==[2.,9.]
    assert int(q.num_batches_tracked)==2
    assert bool(q.stats_frozen)


def test_explicit_training_flag_does_not_choose_running_range_in_eval():
    """Characterize current reference calibration semantics (not idealized)."""
    q=SpatialAdaptiveQuantization(smooth_transitions=False, per_channel=True).eval()
    x=torch.tensor([[[[-1., 0., 1.]]]])
    z=torch.tensor([[[[-20., 0., 20.]]]])
    q(x,torch.full((1,1,1),8.),training=True)
    out=q(z,torch.full((1,1,1),8.),training=True)
    assert torch.allclose(q.running_max.flatten(),torch.tensor([1.19]))
    assert out.max() > 19  # the dynamic per-image range is actually used
    q.freeze_calibration()
    frozen=q(z,torch.full((1,1,1),8.),training=False)
    assert frozen.max() < 2
