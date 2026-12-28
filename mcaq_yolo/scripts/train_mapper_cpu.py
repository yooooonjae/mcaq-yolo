"""Train only the allocation mapper on COCO train2017, using frozen FP32 teacher.

A constrained CPU pilot (not full paper QAT). Data order and stopping epoch are
fixed before any holdout evaluation. No ground-truth annotation is consumed.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from importlib.metadata import version

import torch
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator

from ..models.mcaq_yolo import MCAQYOLO, kd_logit_loss
from .mapper_calibration import logits_by_level, fit_bias
from ..utils.bit_diagnostics import BitDiagnostics


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def split_indices(ids, calibration_count, training_count):
    if calibration_count <= 0 or training_count <= 0 or len(set(ids)) != len(ids):
        raise ValueError("invalid counts or duplicate image IDs")
    if calibration_count + training_count > len(ids):
        raise ValueError("too few source training images")
    return ids[:calibration_count], ids[calibration_count:calibration_count+training_count]


def freeze_except_mapper(model):
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.bit_mapper.parameters():
        parameter.requires_grad_(True)
    # Only wrapper dispatches continuous/fractional QAT; children stay in eval
    # so detector/morphology/mapper BN running buffers cannot change.
    model.training = True
    assert not model.model.training and not model.bit_mapper.training


def snapshot(module):
    return {name:t.detach().clone() for name,t in module.state_dict().items()}


def difference(module, before):
    return max((float((t.detach().float()-before[name].float()).abs().max())
                for name,t in module.state_dict().items()), default=0.)


def grad_norm(grads):
    return float(sum(g.detach().double().square().sum() for g in grads
                     if g is not None).sqrt())


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--images", required=True, type=Path, help="COCO128 images/train2017")
    p.add_argument("--data", required=True, type=Path, help="dataset class metadata YAML")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--calibration-count", type=int, default=16)
    p.add_argument("--training-count", type=int, default=32)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=0.0005)
    p.add_argument("--budget-weight", type=float, default=10.)
    args=p.parse_args(argv)
    if min(args.epochs,args.threads,args.calibration_count,args.training_count) < 1 or args.lr<=0 or args.budget_weight<=0:
        p.error("all training parameters must be positive")
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    start=perf_counter()
    v=DetectionValidator(args=dict(task="detect",mode="val",imgsz=640,rect=False,workers=0,
        batch=1,half=False,device="cpu",plots=False),save_dir=args.out)
    v.stride,v.training,v.nc,v.end2end=32,False,80,False
    v.data=yaml.safe_load(args.data.read_text())
    def loader():
        return v.get_dataloader(str(args.images.resolve()),1)
    paths=loader().dataset.im_files
    ids=[int(Path(path).stem) for path in paths]
    cal_ids,train_ids=split_indices(ids,args.calibration_count,args.training_count)
    def batches(selected):
        wanted=set(selected)
        observed=[]
        for batch in loader():
            iid=int(Path(batch["im_file"][0]).stem)
            if iid in wanted:
                observed.append(iid)
                yield iid,batch["img"].float()/255.
            if len(observed)==len(wanted):
                break
        if observed!=selected:
            raise ValueError("observed training/calibration ID order differs")
    q=MCAQYOLO(str(args.weights),device="cpu",smooth_transitions=False,
               target_bits=4,allocation_policy="adaptive").float().eval()
    teacher=YOLO(str(args.weights)).model.float().eval()
    teacher.requires_grad_(False)
    samples={}
    with torch.no_grad():
        for _,x in batches(cal_ids):
            _,aux=q(x,quantize=False)
            for k,z in logits_by_level(q,aux).items():
                samples.setdefault(k,[]).append(z)
        delta,fitmean=fit_bias({k:torch.cat(z) for k,z in samples.items()},target=4.)
        q.bit_mapper.mapping_network[-2].bias.add_(delta)
        assert q.calibrate((x for _,x in batches(cal_ids)),num_images=len(cal_ids))==len(cal_ids)
    freeze_except_mapper(q)
    before_mapper=snapshot(q.bit_mapper)
    before_detector=snapshot(q.model)
    before_morph=snapshot(q.complexity_analyzer)
    before_quant=snapshot(q.quantizers)
    params=list(q.bit_mapper.parameters())
    optimizer=torch.optim.Adam(params,lr=args.lr)
    result=dict(checkpoint_sha256=digest(args.weights), seed=args.seed, epochs=args.epochs,
        gate_enabled=False, morphology_seed=args.seed, mapper_bn="eval; affine trainable",
        versions={k:version(k) for k in ("torch","ultralytics","torchvision","numpy","opencv-python")},
        threads=args.threads, lr=args.lr,budget_weight=args.budget_weight,
        fit_offset=delta,fit_policy_mean=fitmean,calibration_ids=cal_ids,train_ids=train_ids,
        input_images={str(i):digest(path) for i,path in zip(ids,paths) if i in set(cal_ids+train_ids)},
        trainable_parameters=[name for name,v in q.named_parameters() if v.requires_grad],
        epochs_log=[],steps=[])
    for epoch in range(args.epochs):
        train_start=perf_counter()
        kd_vals,budget_vals,loss_vals,grad_vals=[],[],[],[]
        diag=BitDiagnostics()
        for iid,x in batches(train_ids):
            with torch.no_grad():
                teacher_raw=teacher(x)
            optimizer.zero_grad(set_to_none=True)
            raw,aux=q(x,quantize=True,precision_progress=1.)
            kd=kd_logit_loss(raw,teacher_raw)
            if kd is None or not kd.requires_grad:
                raise RuntimeError("raw teacher matching not differentiable")
            budget=(aux["avg_bits"]-4).square()
            loss=kd+args.budget_weight*budget
            if not result["steps"]:
                kd_norm=grad_norm(torch.autograd.grad(kd,params,retain_graph=True,allow_unused=True))
                result["first_step_kd_only_gradient_l2"]=kd_norm
                if not torch.isfinite(torch.tensor(kd_norm)) or kd_norm<=0:
                    raise RuntimeError("KD path has zero or nonfinite mapper gradient")
            loss.backward()
            gn=grad_norm([v.grad for v in params])
            if not torch.isfinite(torch.tensor(gn)) or gn<=0:
                raise RuntimeError("zero/nonfinite mapper gradient")
            optimizer.step()
            q.bit_mapper.enforce_weight_constraints()
            if any(p.grad is not None for name,p in q.named_parameters() if not p.requires_grad):
                raise RuntimeError("frozen parameter received gradient")
            diag.update(aux)
            kd_vals.append(float(kd.detach()))
            budget_vals.append(float(budget.detach()))
            loss_vals.append(float(loss.detach()))
            grad_vals.append(gn)
            result["steps"].append(dict(epoch=epoch+1,image_id=iid,kd=kd_vals[-1],
                budget=budget_vals[-1],loss=loss_vals[-1],gradient_l2=gn,
                policy_mean=float(aux["avg_bits"].detach())))
        mean=lambda values:sum(values)/len(values)
        summary=dict(epoch=epoch+1,num_images=len(kd_vals),kd=mean(kd_vals),budget=mean(budget_vals),
            loss=mean(loss_vals),gradient_l2=mean(grad_vals),bit_diagnostics=diag.result(target=4),
            elapsed_seconds=perf_counter()-train_start)
        result["epochs_log"].append(summary)
        print("epoch",epoch+1,"kd",summary["kd"],"mean",summary["bit_diagnostics"]["policy_mean_bits"],
              "elapsed",summary["elapsed_seconds"],flush=True)
        (args.out/"training.json").write_text(json.dumps(result,indent=2)+"\n")
    result["mapper_max_abs_change_from_bias_init"]=difference(q.bit_mapper,before_mapper)
    result["detector_max_abs_change"]=difference(q.model,before_detector)
    result["morphology_max_abs_change"]=difference(q.complexity_analyzer,before_morph)
    result["quantizer_max_abs_buffer_change"]=difference(q.quantizers,before_quant)
    if result["mapper_max_abs_change_from_bias_init"]<=0 or any(result[k]!=0 for k in [
        "detector_max_abs_change","morphology_max_abs_change","quantizer_max_abs_buffer_change"]):
        raise RuntimeError("parameter change invariants violated")
    q.eval()
    diag=BitDiagnostics()
    with torch.no_grad():
        for _,x in batches(train_ids):
            _,aux=q(x,quantize=True)
            diag.update(aux)
    result["final_training_integer_bit_diagnostics"]=diag.result(target=4)
    # Save just the learned mapper; evaluation reloads with seed and the same
    # frozen backbone, and separately recalibrates the observer like baselines.
    torch.save(q.bit_mapper.state_dict(),args.out/"mapper.pt")
    result["mapper_sha256"]=digest(args.out/"mapper.pt")
    result["elapsed_seconds"]=perf_counter()-start
    (args.out/"training.json").write_text(json.dumps(result,indent=2)+"\n")
    print("saved",args.out/"mapper.pt",flush=True)


if __name__=="__main__":
    main()
