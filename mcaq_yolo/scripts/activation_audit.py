"""CPU-only audit of the uniform 8-bit activation QDQ drop on fixed COCO images.

This diagnostic uses only the three repository backbone taps C3/C4/C5, retains
floating-point computation and does not change default MCAQ training/inference.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import yaml
from pycocotools.coco import COCO
from ultralytics import YOLO
from ultralytics.data.converter import coco80_to_coco91_class
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils.ops import scale_boxes

from ..core.quantization import SpatialAdaptiveQuantization, QuantizationParameters
from ..models.mcaq_yolo import MCAQYOLO
from .pretrained_cpu import checksum, official_scores


class ErrorAudit:
    """Pool squared clipping/rounding contributions and counts over all images."""
    def __init__(self):
        self.stats = {}

    def update(self, key, x, y, scale, zp):
        row = self.stats.setdefault(str(key), dict(n=0, clipped=0, signal_ss=0.,
                                                      error_ss=0., clip_ss=0., round_ss=0.,
                                                      cross=0., scale_min=float("inf"),
                                                      scale_max=0., scale_mean_sum=0., images=0))
        lo, hi = (-128-zp)*scale, (127-zp)*scale
        clamped = x.clamp(min=lo, max=hi)
        c = x - clamped
        r = clamped - y
        row["n"] += x.numel()
        row["clipped"] += ((x < lo) | (x > hi)).sum().item()
        for src, dst in ((x, "signal_ss"), (x-y, "error_ss"), (c, "clip_ss"), (r, "round_ss")):
            row[dst] += src.square().sum(dtype=torch.float64).item()
        row["cross"] += 2*(c*r).sum(dtype=torch.float64).item()
        row["scale_min"] = min(row["scale_min"], scale.min().item())
        row["scale_max"] = max(row["scale_max"], scale.max().item())
        row["scale_mean_sum"] += scale.mean().item()
        row["images"] += 1

    def result(self):
        out = {}
        for key, r in self.stats.items():
            n = r["n"]
            out[key] = dict(**r, clip_fraction=r["clipped"]/n,
                            signal_rms=(r["signal_ss"]/n)**.5, error_rms=(r["error_ss"]/n)**.5,
                            clip_rms=(r["clip_ss"]/n)**.5, round_rms=(r["round_ss"]/n)**.5,
                            normalized_rmse=(r["error_ss"]/max(1e-30,r["signal_ss"]))**.5,
                            clipping_share_of_squared_error=r["clip_ss"]/max(1e-30,r["error_ss"]),
                            mean_scale=r["scale_mean_sum"]/r["images"])
        return out


def weight_qdq(model):
    """Independent W8-only per-output-channel affine simulation, FP32 bias/compute."""
    n, total, err = 0, 0., 0.
    convs = 0
    qp = QuantizationParameters(8)
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            w = m.weight
            dims = tuple(range(1,w.ndim))
            s,z = qp.compute_scale_zeropoint(w.amin(dims,keepdim=True), w.amax(dims,keepdim=True))
            new = (torch.round(w/s+z).clamp(-128,127)-z)*s
            n += w.numel()
            total += w.square().sum(dtype=torch.float64).item()
            err += (new-w).square().sum(dtype=torch.float64).item()
            convs += 1
            w.copy_(new)
    return dict(conv_count=convs, weight_elements=n, normalized_rmse=(err/total)**.5)


def update_envelope(q, x):
    """Static per-channel union of observed calibration extrema; no val data."""
    lo, hi = x.amin((0,2,3),keepdim=True), x.amax((0,2,3),keepdim=True)
    q.running_min = lo if q.running_min is None else torch.minimum(q.running_min,lo)
    q.running_max = hi if q.running_max is None else torch.maximum(q.running_max,hi)
    q.num_batches_tracked += 1
    q.freeze_calibration()


def transfer_range(q):
    """Small static range metadata, per channel and actual signed scale."""
    s,z = QuantizationParameters(8).compute_scale_zeropoint(q.running_min,q.running_max)
    return dict(batches=int(q.num_batches_tracked), min=q.running_min.flatten().tolist(),
                max=q.running_max.flatten().tolist(), scale=s.flatten().tolist(),
                zero_point=z.flatten().tolist())


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True,exist_ok=True)
    kw = dict(task="detect",mode="val",imgsz=640,rect=False,workers=0,batch=1,half=False,
              conf=.001,iou=.7,max_det=300,device="cpu",plots=False)
    v = DetectionValidator(args=kw,save_dir=args.out)
    v.stride,v.training,v.nc,v.end2end=32,False,80,False
    v.data=yaml.safe_load((args.val/"data.yaml").read_text())
    def loader(path):
        return v.get_dataloader(str(path.resolve()),1)
    val=loader(args.val/"images/val2017")
    ids=[int(Path(p).stem) for p in val.dataset.im_files]
    anno=args.val/"instances_val2017.json"
    coco=COCO(str(anno))
    if set(ids)!=set(coco.imgs) or len(ids)!=64 or len(ids)!=len(set(ids)):
        raise ValueError("Audit requires original 64-image subset")
    cal=[]
    for i,b in enumerate(loader(args.calibration_images)):
        if i>=args.calibration_count:
            break
        cal.append((int(Path(b["im_file"][0]).stem), b["img"].float()/255.))
    cal_ids=[i for i,x in cal]
    assert len(cal_ids)==args.calibration_count and len(set(cal_ids))==len(cal_ids) and not set(cal_ids)&set(ids)
    catids=coco80_to_coco91_class()
    ref=MCAQYOLO(str(args.weights),device="cpu",smooth_transitions=False,
                target_bits=8,allocation_policy="uniform").float().eval()
    layers=list(ref.backbone_out_indices)
    results=dict(checkpoint_sha256=checksum(args.weights),annotation_sha256=checksum(anno),
                 validation_ids=ids,calibration_ids=cal_ids,settings=kw,threads=args.threads,
                 levels=layers,ema_first_image_weight=.99**(len(cal_ids)-1),modes={})
    # Predetermined arms: weights remain FP32 unless explicitly named W8.
    variants=("fp32","w8_only","a8_ema","a8_ema_reverse","a8_envelope",
              "a8_dynamic_channel","a8_dynamic_tensor","a8_repo_exact")
    if args.modes:
        if not set(args.modes) <= set(variants):
            raise ValueError("unknown audit mode")
        variants=tuple(args.modes)
    for mode in variants:
        started=time.monotonic()
        model=YOLO(str(args.weights)).model.float().eval()
        wstat=weight_qdq(model) if mode=="w8_only" else None
        audit=ErrorAudit()
        qdict={}
        phase={"cal":False}
        handles=[]
        used=[]
        ranges={}
        if mode == "a8_repo_exact":
            model = MCAQYOLO(str(args.weights),device="cpu",smooth_transitions=False,
                             target_bits=8,allocation_policy="uniform").float().eval()
            assert model.calibrate((x for i,x in cal),num_images=len(cal))==len(cal)
            for key,quan in model.quantizers.items():
                def audit_hook(m,args_,y,k=key):
                    x=args_[0]
                    s,z=m.get_calibration_params(x,8)
                    audit.update(k,x,y,s,z)
                handles.append(quan.register_forward_hook(audit_hook))
            ranges={str(key):transfer_range(quan) for key,quan in model.quantizers.items()}
            used=cal_ids.copy()
        elif mode.startswith("a8_"):
            for idx in layers:
                q=SpatialAdaptiveQuantization(smooth_transitions=False,
                                              per_channel=mode!="a8_dynamic_tensor").eval()
                qdict[idx]=q
                def hook(m, args_, x, key=idx, quan=q):
                    if phase["cal"]:
                        if mode=="a8_envelope":
                            update_envelope(quan,x)
                        else:
                            quan.update_running_stats(x)
                        # EMA update remains enabled on the next call, but running
                        # range is selected here exactly as in the repository's
                        # calibrating=True QDQ. Frozen flag is not set prematurely.
                        quan.train()
                        y=quan.quantize_tensor(x,8,training=False)
                        quan.eval()
                        return y
                    s,z=quan.get_calibration_params(x,8)
                    y=quan.quantize_tensor(x,8,training=False)
                    audit.update(key,x,y,s,z)
                    return y
                handles.append(model.model[idx].register_forward_hook(hook))
        if mode.startswith(("a8_ema","a8_envelope")):
            phase["cal"]=True
            for i,x in (list(reversed(cal)) if mode=="a8_ema_reverse" else cal):
                model(x)
                used.append(i)
            phase["cal"]=False
            for key,quan in qdict.items():
                quan.freeze_calibration()
                ranges[str(key)]=transfer_range(quan)
        digest=hashlib.sha256()
        records=[]
        observed=[]
        for b in val:
            iid=int(Path(b["im_file"][0]).stem)
            observed.append(iid)
            x=b["img"].float()/255.
            digest.update(hashlib.sha256(x.numpy().tobytes()).digest())
            raw=model(x)
            if mode == "a8_repo_exact":
                raw=raw[0]
            d=v.postprocess(raw)[0]
            boxes=d["bboxes"].clone()
            scale_boxes(x.shape[-2:],boxes,b["ori_shape"][0],ratio_pad=b["ratio_pad"][0])
            for coords,score,cat in zip(boxes.tolist(),d["conf"].tolist(),d["cls"].tolist()):
                x1,y1,x2,y2=coords
                if x2<=x1 or y2<=y1:
                    continue
                records.append(dict(image_id=iid,category_id=catids[int(cat)],score=score,
                                    bbox=[x1,y1,x2-x1,y2-y1]))
        assert observed==ids
        stat=dict(official=official_scores(coco, records,ids),input_digest_sha256=digest.hexdigest(),
                  observed_calibration_ids=used,weight_qdq=wstat,ranges=ranges,activation_error=audit.result(),
                  elapsed_seconds=time.monotonic()-started,detections=len(records))
        results["modes"][mode]=stat
        (args.out/"results.json").write_text(json.dumps(results,indent=2)+"\n")
        print(mode,stat["official"],{k:dict(clip=v["clip_fraction"],rmse=v["normalized_rmse"])
                                     for k,v in stat["activation_error"].items()},flush=True)
        for h in handles:
            h.remove()
    assert len({m["input_digest_sha256"] for m in results["modes"].values()})==1
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--val",type=Path,required=True)
    p.add_argument("--calibration-images",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--calibration-count",type=int,default=16)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--modes",nargs="+",help="optional diagnostic arm subset; default all")
    a=p.parse_args()
    if min(a.threads,a.calibration_count)<1:
        p.error("threads and calibration count must be positive")
    run(a)


if __name__=="__main__":
    main()
