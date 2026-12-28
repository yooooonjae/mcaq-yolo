"""Opt-in static range calibration controls, independent of held-out labels.

Layerwise envelope collection allows downstream ranges to observe the same
fixed upstream QDQ ranges they consume during subsequent inference. This
diagnostic leaves the original EMA calibrator and inference defaults intact.
"""
import hashlib
import json

import torch

from ..core.quantization import QuantizationParameters


def summarize_calibration(model, bits=8):
    """Return frozen per-channel min/max and scale/ZP summary plus canonical digest.

    The digest hashes canonical JSON of the exact per-channel range vectors,
    independent of summary formatting and comparable across paired arms.
    `bits` is only for the scale summary; range vectors do not depend on bit
    width directly (though the calibrating policy changes downstream activations).
    """
    vectors, summaries = {}, {}
    for i in model.backbone_out_indices:
        key = str(i)
        q = model.quantizers[key]
        if q.running_min is None or q.running_max is None or not bool(q.stats_frozen):
            raise ValueError(f"quantizer {key} does not have frozen ranges")
        lo, hi = q.running_min.detach().cpu().float(), q.running_max.detach().cpu().float()
        if lo.shape != hi.shape or not torch.isfinite(lo).all() or not torch.isfinite(hi).all() or (lo > hi).any():
            raise ValueError(f"invalid range vectors at layer {key}")
        scale, zp = QuantizationParameters(bits).compute_scale_zeropoint(lo,hi)
        vectors[key] = dict(min=lo.flatten().tolist(),max=hi.flatten().tolist(),
                            shape=list(lo.shape),batches=int(q.num_batches_tracked))
        def stats(t):
            a=t.flatten()
            return dict(count=a.numel(),minimum=float(a.min()),maximum=float(a.max()),
                        mean=float(a.mean()))
        summaries[key]=dict(frozen=True,batches=int(q.num_batches_tracked),shape=list(lo.shape),
                            min=stats(lo),max=stats(hi),scale=stats(scale),zero_point=stats(zp))
    payload=json.dumps(vectors,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return dict(levels=summaries,range_vectors_sha256=hashlib.sha256(payload).hexdigest(),
                scale_summary_bits=bits)


@torch.inference_mode(False)
@torch.no_grad()
def calibrate_static_envelope(model, images):
    """Fit a static per-channel activation extrema envelope sequentially by tap.

    `images`: list/tuple of already preprocessed normalized finite BCHW float32
    tensors on the model device; labels/validation inputs are unnecessary.
    The caller is responsible for selecting only its calibration split.

    At each tap all upstream taps keep previously computed frozen ranges.
    The target and remaining downstream taps are still dynamic. A pre-hook
    gathers the actual target tap quantizer input extrema on each calibration
    forward; the target range freezes only after all input batches complete.
    This repeats exactly once per tap. All modes are restored on exit and a
    failure clears partial ranges rather than leaving a half-calibrated model.
    """
    if not isinstance(images,(list,tuple)) or not images:
        raise ValueError("images must be a nonempty list/tuple of BCHW tensors")
    for x in images:
        if (not torch.is_tensor(x) or x.ndim!=4 or x.shape[1]!=3 or any(n==0 for n in x.shape)
                or x.dtype!=torch.float32 or not torch.isfinite(x).all()
                or x.min()<0 or x.max()>1):
            raise ValueError("expected normalized finite CPU/device BCHW float32 RGB tensors")
    indices=list(model.backbone_out_indices)
    if not indices or indices!=sorted(set(indices)):
        raise ValueError("expected nonempty backbone tap indices in dependency order")
    qs=[model.quantizers[str(i)] for i in indices]
    if any(q.calibration_mode!="minmax" or not q.per_channel for q in qs):
        raise ValueError("static envelope requires per-channel minmax quantizers")
    modes={m:m.training for m in model.modules()}
    total=sum(int(x.shape[0]) for x in images)
    for q in qs:
        # Model or prior observer buffers can have been constructed while the
        # caller was in inference_mode. Normalize mutable observer counters
        # before updating them outside that mode.
        for name in ("num_batches_tracked","stats_frozen"):
            value=getattr(q,name)
            if value.is_inference():
                setattr(q,name,value.clone())
        q.reset_calibration()
    model.eval()
    try:
        for i, q in enumerate(qs):
            if not all(bool(prev.stats_frozen) for prev in qs[:i]) or any(bool(later.stats_frozen) for later in qs[i:]):
                raise RuntimeError("unexpected quantizer freeze order")
            lo=hi=None
            seen_batches=seen_images=0
            def capture(module, args):
                nonlocal lo,hi,seen_batches,seen_images
                x=args[0].detach()
                a,b=x.amin((0,2,3),keepdim=True),x.amax((0,2,3),keepdim=True)
                lo=a if lo is None else torch.minimum(lo,a)
                hi=b if hi is None else torch.maximum(hi,b)
                seen_batches+=1
                seen_images+=x.shape[0]
            handle=q.register_forward_pre_hook(capture)
            try:
                for batch in images:
                    model(batch,quantize=True)
            finally:
                handle.remove()
            if seen_batches!=len(images) or seen_images!=total or lo is None:
                raise RuntimeError(f"target tap {indices[i]} expected {len(images)} batches/{total} images but saw {seen_batches}/{seen_images}")
            if not torch.isfinite(lo).all() or not torch.isfinite(hi).all() or (lo>hi).any():
                raise RuntimeError(f"nonfinite/invalid observed range at tap {indices[i]}")
            q.running_min=lo.clone()
            q.running_max=hi.clone()
            q.num_batches_tracked.fill_(seen_batches)
            q.freeze_calibration()
        result=summarize_calibration(model)
        assert all(v["batches"]==len(images) and v["frozen"] for v in result["levels"].values())
        return dict(method="layerwise_sequential_static_envelope",input_images=total,
                    input_batches=len(images),backbone_passes=len(indices),
                    observed_quantizer_images_per_level={str(k):total for k in indices},**result)
    except BaseException:
        for q in qs:
            q.reset_calibration()
        raise
    finally:
        for m,training in modes.items():
            m.training=training
