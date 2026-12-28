import pytest
from mcaq_yolo.scripts.merge_pretrained_runs import REQUIRED,merge_runs


def test_merge_rejects_duplicate_arms_or_preprocessing_mismatch():
    base={k:None for k in REQUIRED}
    m=dict(input_digest_sha256="x",bit_diagnostics={})
    a=dict(base,modes={"a":m},threads=2)
    b=dict(base,modes={"b":m},threads=2)
    assert set(merge_runs([a,b])["modes"])=={"a","b"}
    with pytest.raises(ValueError,match="duplicate"):
        merge_runs([a,a])
    with pytest.raises(ValueError,match="preprocessed"):
        merge_runs([a,dict(base,modes={"b":dict(m,input_digest_sha256="y")},threads=1)])


def test_merge_rejects_range_protocol_mismatch():
    base={k:None for k in REQUIRED}
    m=dict(input_digest_sha256="x",bit_diagnostics={})
    a=dict(base,modes={"a":m},threads=2,activation_calibration="ema")
    b=dict(base,modes={"b":m},threads=2,activation_calibration="envelope")
    with pytest.raises(ValueError,match="incompatible"):
        merge_runs([a,b])
