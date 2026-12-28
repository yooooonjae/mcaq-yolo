"""Opt-in, label-free output-logit centering diagnostic (not paper QAT)."""
import torch


def logits_by_level(model, auxiliary):
    """Read the actual last linear outputs BEFORE sigmoid, temperature and rounding."""
    mapper = model.bit_mapper
    result = {}
    for level, complexity in zip(auxiliary["feature_layers"], auxiliary["complexity_map"]):
        z = mapper.create_augmented_features(complexity.clamp(0, 1).reshape(-1, 1))
        result[str(level)] = mapper.mapping_network[:-1](z).flatten().detach().cpu()
    return result


def summarize(logits):
    return {k: dict(count=len(x), minimum=float(x.min()), median=float(x.median()),
                    maximum=float(x.max()), mean=float(x.mean()),
                    continuous_min=float((2+6*x.sigmoid()).min()),
                    continuous_max=float((2+6*x.sigmoid()).max()),
                    rounded_histogram=torch.bincount((2+6*x.sigmoid()).round().long(),
                                                     minlength=9)[2:].tolist())
            for k,x in logits.items()}


def fit_bias(logits, target=4.):
    """Match the paper's equal-level mean of rounded bits on calibration logits.

    One global scalar only, monotonicity preserved; ties choose closest measured
    budget. Does not access any labels, modify morphology or detector weights.
    """
    if not 2 < target < 8 or not logits or any(not x.numel() or not x.isfinite().all()
                                             for x in logits.values()):
        raise ValueError("expected nonempty finite logits and interior target")
    def mean(delta):
        return sum(float((2+6*(v+delta).sigmoid()).round().mean()) for v in logits.values())/len(logits)
    lo,hi = -max(float(x.max()) for x in logits.values())-20, -min(float(x.min()) for x in logits.values())+20
    for _ in range(64):
        mid=(lo+hi)/2
        if mean(mid)<target:
            lo=mid
        else:
            hi=mid
    delta=min((lo,hi),key=lambda d:abs(mean(d)-target))
    return delta,mean(delta)
