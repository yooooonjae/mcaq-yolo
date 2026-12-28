"""Small CPU audit of precision gradients and monotone mapper constraints.

No validation images or labels are used. The optional real-image probe uses
only the first numeric COCO128 train2017 images and performs no optimizer step.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from ..core.quantization import SpatialAdaptiveQuantization
from ..core.bit_allocation import ComplexityToBitMappingNetwork, interpolate_precision


def frozen_quantizer():
    q=SpatialAdaptiveQuantization(smooth_transitions=False,per_channel=True).eval()
    q.running_min=torch.tensor([[[[-1.]]]])
    q.running_max=torch.tensor([[[[1.4]]]])
    q.freeze_calibration()
    return q


def make_tile_derivative(q,x,b):
    """Analytic dy/db on open intervals (frozen affine range)."""
    floor=b.detach().floor().long()
    masks=[]
    for idx in range(b.numel()):
        mask=torch.zeros_like(b)
        mask.flatten()[idx]=1.
        mask=F.interpolate(mask[:,None],size=x.shape[2:],mode="nearest")
        k=int(floor.flatten()[idx])
        lo=q.quantize_tensor(x,k,training=False)
        hi=q.quantize_tensor(x,min(k+1,8),training=False)
        masks.append(mask*(hi-lo))
    return masks


def synthetic_precision():
    q=frozen_quantizer()
    x=torch.tensor([[[[-.77,-.16,.123,.39],[.91,.035,.51,1.31]]]])
    b=torch.tensor([[[2.35,3.8],[4.25,7.2]]],requires_grad=True)
    y=q(x,b,training=True)
    loss=(y-x).square().mean()
    g=torch.autograd.grad(loss,b)[0].detach().flatten()
    analytical=torch.stack([((y.detach()-x)*2*d/x.numel()).sum() for d in make_tile_derivative(q,x,b)])
    eps=0.001
    finite=[]
    for i in range(b.numel()):
        off=torch.zeros_like(b)
        off.flatten()[i]=eps
        fn=lambda z:(q(x,z.detach(),training=True)-x).square().mean()
        finite.append((fn(b+off)-fn(b-off))/(2*eps))
    finite=torch.stack(finite)
    torch.testing.assert_close(g,analytical,rtol=1e-5,atol=1e-7)
    torch.testing.assert_close(g,finite,rtol=.01,atol=3e-5)
    # Integer knot: one-sided derivative to the next bit is chosen by floor.
    knot=torch.tensor([[[4.0]]],requires_grad=True)
    fn=lambda t:q(x,t,training=True).square().mean()
    l=fn(knot)
    at=float(torch.autograd.grad(l,knot)[0])
    left=float((l.detach()-fn(knot.detach()-eps))/eps)
    right=float((fn(knot.detach()+eps)-l.detach())/eps)
    cap=torch.tensor([[[8.0]]],requires_grad=True)
    cap_task=float(torch.autograd.grad(fn(cap),cap)[0])
    cap_budget=float(torch.autograd.grad((cap.mean()-4).square(),cap)[0])
    # Zero is exactly represented by every affine bit level: adjacent outputs tie.
    tie=torch.tensor([[[3.5]]],requires_grad=True)
    z=q(torch.zeros_like(x),tie,training=True)
    tie_gradient=float(torch.autograd.grad(z.sum(),tie)[0])
    # At progress zero even the budget gradient cannot flow through continuation.
    u=torch.tensor([[[3.6]]],requires_grad=True)
    progress0=interpolate_precision(u,0.)
    warmup_gradient=float(torch.autograd.grad((progress0.mean()-4).square(),u)[0])
    assert abs(cap_task)==abs(tie_gradient)==abs(warmup_gradient)==0. and cap_budget==8.
    return dict(features=x.tolist(),bits=b.detach().tolist(),frozen_min=-1.,frozen_max=1.4,
        task_loss=float(loss.detach()),analytic_grad=analytical.tolist(),autograd_grad=g.tolist(),
        central_fd=finite.tolist(),max_analytic_error=float((g-analytical).abs().max()),
        max_fd_error=float((g-finite).abs().max()),fd_epsilon=eps,
        integer_knot=dict(bit=4,autograd_derivative=at,left_fd=left,right_fd=right),
        cap_task_gradient=cap_task,cap_budget_gradient=cap_budget,tied_adjacent_gradient=tie_gradient,
        warmup_gradient=warmup_gradient)


def curve(mapper):
    c=torch.linspace(0,1,101).reshape(1,1,-1).requires_grad_(True)
    b=mapper(c,return_continuous=True)
    grad=torch.autograd.grad(b.sum(),c)[0]
    return dict(min=float(b.detach().min()),max=float(b.detach().max()),
                rounded_widths=sorted(set(b.detach().round().int().flatten().tolist())),
                min_dbit_dcomplexity=float(grad.min()),max_dbit_dcomplexity=float(grad.max()),
                mean_dbit_dcomplexity=float(grad.mean()),
                monotonic=bool((b.detach().flatten().diff()>=-1e-6).all()))


def mapper_curve(seed):
    torch.manual_seed(seed)
    m=ComplexityToBitMappingNetwork().eval()
    unshifted=curve(m)
    # Shift only using a synthetic reference complexity C=.5, not real val.
    with torch.no_grad():
        z=m.create_augmented_features(torch.tensor([[.5]]))
        logit=m.mapping_network[:-1](z).item()
        delta=torch.logit(torch.tensor(1/3.)).item()-logit
        m.mapping_network[-2].bias.add_(delta)
    shifted=curve(m)
    # In eval, same complexity always receives the same scalar precision.
    same=torch.tensor([[[.5,.5]]])
    bs=m(same,return_continuous=True)
    torch.testing.assert_close(bs[0,0,0],bs[0,0,1],rtol=0,atol=1e-5)
    assert unshifted["monotonic"] and shifted["monotonic"]
    return dict(seed=seed,unshifted=unshifted,shifted=shifted,offset=delta,
                same_complexity_different_tiles=bs.detach().flatten().tolist())


def flat_grads(loss, params, maps):
    g=torch.autograd.grad(loss,params+maps,retain_graph=True,allow_unused=True)
    def vector(items,targets):
        return torch.cat([(a if a is not None else torch.zeros_like(t)).detach().double().flatten()
                          for a,t in zip(items,targets)])
    return vector(g[:len(params)],params),g[len(params):]


def real_probe(args):
    import cv2
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ..models.mcaq_yolo import MCAQYOLO,kd_logit_loss
    from .mapper_calibration import fit_bias,logits_by_level
    paths=sorted(args.images.glob("*.jpg"))
    if args.images.name!="train2017" or len(paths)<args.calibration_count:
        raise ValueError("expected COCO128 images/train2017 directory")
    paths=paths[:args.calibration_count]
    images=[]
    for p in paths:
        bgr=cv2.imread(str(p))
        pixels=LetterBox(new_shape=(640,640),auto=False)(image=bgr)
        x=torch.from_numpy(pixels[:,:,::-1].copy()).permute(2,0,1).unsqueeze(0).float()/255.
        images.append(x)
    torch.manual_seed(args.seed)
    model=MCAQYOLO(str(args.weights),device="cpu",smooth_transitions=False,
                   target_bits=4,allocation_policy="adaptive").float().eval()
    teacher=YOLO(str(args.weights)).model.float().eval()
    teacher.requires_grad_(False)
    with torch.no_grad():
        samples={}
        for x in images:
            _,aux=model(x,quantize=False)
            for k,z in logits_by_level(model,aux).items():
                samples.setdefault(k,[]).append(z)
        delta,fitmean=fit_bias({k:torch.cat(v) for k,v in samples.items()},4.)
        assert model.calibrate(images,num_images=len(images))==len(images)
        t=teacher(images[0])
    for p in model.parameters():
        p.requires_grad_(False)
    params=list(model.bit_mapper.parameters())
    for p in params:
        p.requires_grad_(True)
    model.training=True  # fractional dispatch; child BN and range buffers frozen
    modes={}
    for mode in ("unshifted","bias_centered"):
        if mode=="bias_centered":
            with torch.no_grad():
                model.bit_mapper.mapping_network[-2].bias.add_(delta)
        raw,aux=model(images[0],quantize=True,precision_progress=1.)
        kd=kd_logit_loss(raw,t)
        budget=(aux["avg_bits"]-4).square()
        maps=aux["bit_map"]
        ga,ta=flat_grads(kd,params,maps)
        gb,tb=flat_grads(budget,params,maps)
        n1,n2=float(ga.norm()),float(gb.norm())
        def cosine(a,b):
            den=float(a.norm()*b.norm())
            return None if den==0. else float(torch.dot(a,b)/den)
        def mstats(g):
            v=g.detach().flatten()
            return dict(l2=float(v.double().norm()),min=float(v.min()),max=float(v.max()),
                        nonzero=int(torch.count_nonzero(v)))
        modes[mode]=dict(kd=float(kd.detach()),budget=float(budget.detach()),
                policy_mean=float(aux["avg_bits"].detach()),task_param_grad_l2=n1,
                budget_param_grad_l2=n2,weighted_budget_to_task_ratio=None if not n1 else 10*n2/n1,
                task_budget_cosine=cosine(ga,gb),mapper_curve=curve(model.bit_mapper),
                levels={str(k):dict(bits_min=float(b.min().detach()),bits_max=float(b.max().detach()),
                           task_tile_gradient=mstats(a),budget_tile_gradient=mstats(c))
                        for k,b,a,c in zip(aux["feature_layers"],maps,ta,tb)})
        del raw,aux,kd,budget,maps,ga,gb,ta,tb
    return dict(checkpoint_sha256=sha256(args.weights.read_bytes()).hexdigest(),seed=args.seed,
        calibration_ids=[int(p.stem) for p in paths],probe_id=int(paths[0].stem),
        probe_tensor_sha256=sha256(images[0].numpy().tobytes()).hexdigest(),
        preprocessing="Ultralytics LetterBox 640 RGB normalized FP32; no labels read",
        ranges="identical frozen original EMA minmax from unshifted ordinary calibration",
        bias_offset=delta,fitted_rounded_policy_mean=fitmean,modes=modes)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--weights",type=Path)
    p.add_argument("--images",type=Path)
    p.add_argument("--calibration-count",type=int,default=16)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if bool(a.weights)!=bool(a.images) or a.calibration_count<1:
        p.error("provide both or neither weights/images; positive calibration count")
    torch.set_num_threads(1)
    result=dict(synthetic=synthetic_precision(),synthetic_mapper_curve=mapper_curve(a.seed))
    if a.weights:
        result["real_training_image"]=real_probe(a)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
