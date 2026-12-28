"""Foreground-aware frozen-detector mapper-only CPU pilot, no holdout access."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter
import random

import torch
import torch.nn.functional as F
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator

from ..models.mcaq_yolo import MCAQYOLO
from ..core.bit_allocation import tile_areas
from ..utils.bit_diagnostics import BitDiagnostics
from .mapper_calibration import logits_by_level, fit_bias
from .static_calibration import calibrate_static_envelope, summarize_calibration
from .train_mapper_cpu import digest, freeze_except_mapper, snapshot, difference, grad_norm


def raw_head(output):
    """Current YOLOv8n Ultralytics eval returns decoded tensor and raw dict."""
    raw=output[1] if isinstance(output,tuple) else output
    if not isinstance(raw,dict) or not all(k in raw for k in ("boxes","scores")):
        raise ValueError("expected YOLOv8 raw boxes/scores dict")
    boxes, scores=raw["boxes"],raw["scores"]
    if boxes.ndim!=3 or scores.ndim!=3 or boxes.shape[1]!=64 or scores.shape[1]!=80 or boxes.shape[0]!=scores.shape[0] or boxes.shape[2]!=scores.shape[2]:
        raise ValueError("expected aligned (B,64,A) DFL and (B,80,A) class logits")
    return boxes,scores


def foreground_task_loss(student,teacher):
    """Label-free confidence-weighted foreground KD and limited background KD."""
    sb,sc=raw_head(student); tb,tc=raw_head(teacher)
    tb,tc=tb.detach(),tc.detach()
    if (sb.shape,sc.shape)!=(tb.shape,tc.shape):
        raise ValueError("teacher/student raw output shapes differ")
    k=min(100,tc.shape[-1])
    confidence,ix=tc.sigmoid().amax(1).topk(k,dim=1)
    weight=confidence / confidence.sum(-1,keepdim=True).clamp_min(1e-8)
    def anchors(z):
        return z.gather(2,ix[:,None,:].expand(-1,z.shape[1],-1))
    x,y=anchors(sb).reshape(sb.shape[0],4,16,k),anchors(tb).reshape(tb.shape[0],4,16,k)
    dfl=F.kl_div(x.log_softmax(2),y.softmax(2),reduction="none").sum(2).mean(1)
    td,sd=anchors(tc),anchors(sc)
    classes=td.topk(3,dim=1).indices
    cls=(sd.gather(1,classes)-td.gather(1,classes)).square().mean(1)
    mask=torch.ones_like(tc[:,0,:],dtype=torch.bool).scatter_(1,ix,False)
    bg_delta=(sc-tc).square().mean(1)
    bg=(bg_delta*mask).sum()/mask.sum().clamp_min(1)
    dfl=(dfl*weight).sum(1).mean()
    cls=(cls*weight).sum(1).mean()
    return dfl+cls+0.05*bg,dict(dfl=dfl,fg_class=cls,bg_class=bg)


def budgets(aux):
    """Equal-level mean and actual activation element-weighted mean, differentiable."""
    total_bits,total_elements=0.,0.
    for b,f in zip(aux["bit_map"],aux["quantized_features"]):
        area=tile_areas(b,f.shape[-2:])*f.shape[1]
        total_bits=total_bits+(b*area).sum()
        total_elements=total_elements+area.sum()*b.shape[0]
    return torch.stack([b.mean() for b in aux["bit_map"]]).mean(),total_bits/total_elements


def split_ids(ids):
    if len(ids)!=128 or len(set(ids))!=128 or list(ids)!=sorted(ids):
        raise ValueError("require exactly 128 distinct COCO128 IDs in ascending order")
    return ids[:16],ids[16:96],ids[96:]


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--images",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True,help="dataset class metadata YAML")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--order-seed",type=int,default=20261228)
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args(argv)
    a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(a.threads)
    torch.manual_seed(42)
    tstart=perf_counter()
    rng=random.Random(a.order_seed)
    v=DetectionValidator(args=dict(task="detect",mode="val",imgsz=640,rect=False,workers=0,
        batch=1,half=False,device="cpu",plots=False),save_dir=a.out)
    v.stride,v.training,v.nc,v.end2end=32,False,80,False
    v.data=yaml.safe_load(a.data.read_text())
    loader=v.get_dataloader(str(a.images.resolve()),1)
    paths=loader.dataset.im_files
    ids=[int(Path(path).stem) for path in paths]
    cal,train,dev=split_ids(ids)
    tensors={}
    for batch in loader:
        i=int(Path(batch["im_file"][0]).stem)
        if i in tensors: raise RuntimeError("repeated input")
        tensors[i]=batch["img"].clone()
    if list(tensors)!=ids:
        raise RuntimeError("input loader did not match declared order")
    def image(i): return tensors[i].float()/255.
    cal_images=[image(i) for i in cal]
    q=MCAQYOLO(str(a.weights),device="cpu",smooth_transitions=False,target_bits=4,allocation_policy="adaptive").float().eval()
    teacher=YOLO(str(a.weights)).model.float().eval()
    teacher.requires_grad_(False)
    samples={}
    with torch.no_grad():
        for x in cal_images:
            _,aux=q(x,quantize=False)
            for k,z in logits_by_level(q,aux).items(): samples.setdefault(k,[]).append(z)
        delta,fitmean=fit_bias({k:torch.cat(z) for k,z in samples.items()},target=4.)
        q.bit_mapper.mapping_network[-2].bias.add_(delta)
        initial_ranges=calibrate_static_envelope(q,cal_images)
    freeze_except_mapper(q)
    before_mapper,before_detector,before_morph,before_quant=[snapshot(m) for m in (q.bit_mapper,q.model,q.complexity_analyzer,q.quantizers)]
    mapper_bn={k:t.clone() for k,t in q.bit_mapper.named_buffers()}
    params=list(q.bit_mapper.parameters())
    opt=torch.optim.Adam(params,lr=.0005)
    result=dict(checkpoint_sha256=digest(a.weights),seed=42,morphology_seed=42,order_seed=a.order_seed,
        epochs=8,threads=a.threads,lr=.0005,gate_enabled=False,mapper_bn="eval; affine trainable",
        budget_weight_policy=2.,budget_weight_element=2.,foreground_top_anchors=100,
        foreground_top_classes=3,background_weight=.05,
        objective="confidence-weighted DFL KL + foreground class logits MSE + .05*background class logits MSE + 2*(policy-4)^2 + 2*(element-4)^2",
        checkpoint_rule="fixed epoch 8; development recalibrated independently after training; not used to select checkpoint",
        calibration_ids=cal,train_ids=train,development_ids=dev,fit_offset=delta,fit_policy_mean=fitmean,
        static_training_calibration=initial_ranges,
        input_images={str(i):digest(path) for i,path in zip(ids,paths)},
        input_tensor_sha256={str(i):__import__("hashlib").sha256(t.numpy().tobytes()).hexdigest() for i,t in tensors.items()},
        trainable_parameters=[name for name,v in q.named_parameters() if v.requires_grad],
        versions={k:version(k) for k in ("torch","ultralytics","torchvision","numpy","opencv-python")},
        epochs_log=[],steps=[])
    for epoch in range(8):
        et=perf_counter()
        order=list(train);rng.shuffle(order)
        diag=BitDiagnostics();steps=[]
        for i in order:
            x=image(i)
            with torch.no_grad(): target=teacher(x)
            opt.zero_grad(set_to_none=True)
            raw,aux=q(x,quantize=True,precision_progress=1.)
            task,parts=foreground_task_loss(raw,target)
            policy,element=budgets(aux)
            bp=(policy-4).square();be=(element-4).square()
            loss=task+2*bp+2*be
            if not result["steps"] and not steps:
                g=grad_norm(torch.autograd.grad(task,params,retain_graph=True,allow_unused=True))
                if g<=0 or not torch.isfinite(torch.tensor(g)): raise RuntimeError("task gradient missing")
                result["first_step_task_only_gradient_l2"]=g
            loss.backward()
            gn=grad_norm([p.grad for p in params])
            if gn<=0 or not torch.isfinite(torch.tensor(gn)): raise RuntimeError("invalid gradient")
            if any(p.grad is not None for p in q.parameters() if not p.requires_grad): raise RuntimeError("frozen gradient")
            opt.step();q.bit_mapper.enforce_weight_constraints()
            diag.update(aux)
            s=dict(epoch=epoch+1,image_id=i,gradient_l2=gn,**{k:float(z.detach()) for k,z in
                dict(task=task,loss=loss,budget_policy=bp,budget_element=be,policy_mean=policy,element_mean=element,**parts).items()})
            steps.append(s)
        result["steps"].extend(steps)
        summary=dict(epoch=epoch+1,num_images=len(steps),elapsed_seconds=perf_counter()-et,
            **{key:sum(s[key] for s in steps)/len(steps) for key in steps[0] if key not in ("epoch","image_id")},
            bit_diagnostics=diag.result(4))
        result["epochs_log"].append(summary)
        (a.out/"training.json").write_text(json.dumps(result,indent=2)+"\n")
        print("epoch",epoch+1,"task",summary["task"],"policy",summary["policy_mean"],"element",summary["element_mean"],"time",summary["elapsed_seconds"],flush=True)
    result["mapper_max_abs_change"]=difference(q.bit_mapper,before_mapper)
    result["detector_max_abs_change"]=difference(q.model,before_detector)
    result["morphology_max_abs_change"]=difference(q.complexity_analyzer,before_morph)
    result["quantizer_max_abs_change"]=difference(q.quantizers,before_quant)
    result["mapper_bn_buffer_max_abs_change"]=max(float((b.float()-mapper_bn[k].float()).abs().max()) for k,b in q.bit_mapper.named_buffers())
    result["static_training_range_digest_after"]=summarize_calibration(q)["range_vectors_sha256"]
    if result["static_training_range_digest_after"]!=initial_ranges["range_vectors_sha256"] or result["mapper_max_abs_change"]<=0 or any(result[key]!=0 for key in ("detector_max_abs_change","morphology_max_abs_change","quantizer_max_abs_change","mapper_bn_buffer_max_abs_change")):
        raise RuntimeError("frozen state invariant failed")
    q.eval()
    # Fixed last-epoch checkpoint. Refit range observer after training on the
    # original calibration split; no development sample influences any fit.
    result["development_calibration"]=calibrate_static_envelope(q,cal_images)
    diag=BitDiagnostics();parts_log=[]
    with torch.no_grad():
        for i in dev:
            x=image(i)
            raw,aux=q(x,quantize=True)
            task,parts=foreground_task_loss(raw,teacher(x))
            diag.update(aux)
            parts_log.append(dict(image_id=i,task=float(task),**{k:float(z) for k,z in parts.items()}))
    result["development"]=dict(bit_diagnostics=diag.result(4),per_image=parts_log,
        **{k:sum(d[k] for d in parts_log)/len(parts_log) for k in ("task","dfl","fg_class","bg_class")})
    torch.save(q.bit_mapper.state_dict(),a.out/"mapper.pt")
    result["mapper_sha256"]=digest(a.out/"mapper.pt")
    result["elapsed_seconds"]=perf_counter()-tstart
    (a.out/"training.json").write_text(json.dumps(result,indent=2)+"\n")
    print("saved",a.out/"mapper.pt",flush=True)


if __name__=="__main__": main()
