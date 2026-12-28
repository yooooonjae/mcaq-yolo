"""Evaluate identical pretrained YOLOv8n weights on a real COCO validation subset.

Runs CPU inference and range calibration. Opt-in mapper calibration changes
one mapper bias only; no detector weight update or optimizer step.
"""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
import time
from pathlib import Path

import torch
import yaml
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO
from ultralytics.data.converter import coco80_to_coco91_class
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils.ops import scale_boxes, xywh2xyxy

from ..models.mcaq_yolo import MCAQYOLO
from ..utils.bit_diagnostics import BitDiagnostics
from ..utils.protocol_evaluation import evaluate_detections
from .mapper_calibration import logits_by_level, summarize, fit_bias
from .static_calibration import calibrate_static_envelope, summarize_calibration


def checksum(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def ground_truth(batch):
    size = batch["ori_shape"][0]
    shape = batch["img"].shape[-2:]
    boxes = xywh2xyxy(batch["bboxes"].clone()) * torch.tensor([shape[1], shape[0]] * 2)
    scale_boxes(shape, boxes, size, ratio_pad=batch["ratio_pad"][0])
    return torch.cat((batch["cls"], boxes), 1)


def official_scores(coco, records, ids):
    # loadRes indexes row zero and cannot handle an empty result.
    if records:
        pred = coco.loadRes(records)
    else:
        pred = COCO()
        pred.dataset = dict(images=list(coco.imgs.values()), categories=list(coco.cats.values()), annotations=[])
        pred.createIndex()
    ev = COCOeval(coco, pred, "bbox")
    ev.params.imgIds = sorted(ids)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return {key: (None if val < 0 else float(val))
            for key, val in zip(("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"), ev.stats)}


@torch.inference_mode()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--val", required=True, type=Path, help="root containing data.yaml, images/val2017 and instances_val2017.json")
    p.add_argument("--calibration-images", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--calibration-count", type=int, default=16)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mapper-calibration", action="store_true", help="add label-free bias calibration and exact-budget shuffle diagnostic")
    p.add_argument("--learned-mapper", type=Path, help="path to a plain trained bit_mapper.state_dict()")
    p.add_argument("--modes", nargs="+", help="run only these named variants; for parallel CPU jobs use separate output directories")
    p.add_argument("--prior-mapper",type=Path,help="optional second prior trained mapper for paired evaluation")
    p.add_argument("--rebudget-trained",action="store_true",help="add calibration-only bias correction to an already trained mapper")
    p.add_argument("--save-predictions", action="store_true", help="save original-coordinate COCO detections locally for paired image bootstrap")
    p.add_argument("--activation-calibration", choices=("ema","envelope"), default="ema",
                   help="default repository EMA or opt-in sequential static min/max envelope")
    args = p.parse_args(argv)
    if min(args.threads, args.calibration_count) < 1:
        p.error("threads and calibration-count must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    kwargs = dict(task="detect", mode="val", imgsz=640, rect=False, workers=0, batch=1,
                  half=False, conf=.001, iou=.7, max_det=300, device="cpu", plots=False)
    v = DetectionValidator(args=kwargs, save_dir=args.out)
    v.stride, v.training, v.nc, v.end2end = 32, False, 80, False
    v.data = yaml.safe_load((args.val / "data.yaml").read_text())
    def loader(path):
        return v.get_dataloader(str(path.resolve()), 1)
    cal = loader(args.calibration_images)
    val = loader(args.val / "images/val2017")
    ids = [int(Path(path).stem) for path in val.dataset.im_files]
    cal_ids = [int(Path(path).stem) for path in cal.dataset.im_files[:args.calibration_count]]
    anno = args.val / "instances_val2017.json"
    coco = COCO(str(anno))
    if (len(set(ids)) != len(ids) or set(ids) != set(coco.imgs)
            or len(cal_ids) != args.calibration_count or set(cal_ids) & set(ids)):
        raise ValueError("invalid calibration or validation IDs")
    cat_ids = coco80_to_coco91_class()
    results = dict(checkpoint_sha256=checksum(args.weights), annotation_sha256=checksum(anno),
                   calibration_image_ids=cal_ids, validation_image_ids=ids, settings=kwargs,
                   seed=args.seed, threads=args.threads, source_annotation_count=len(coco.anns),
                   activation_calibration=args.activation_calibration,
                   versions={k: version(k) for k in ["torch","torchvision","ultralytics","pycocotools","numpy","opencv-python"]},
                   modes={})
    reference = YOLO(str(args.weights)).model.float().eval()
    # Each wrapper starts from exactly the same disk checkpoint and RNG state.
    variants = [("direct_fp32", None), ("repo_fp32_bypass", None), ("uniform4", 4),
                ("uniform8", 8), ("adaptive_untrained", 4)]
    if args.mapper_calibration:
        variants += [("adaptive_bias_calibrated", 4), ("adaptive_bias_shuffled", 4)]
    if args.learned_mapper:
        variants += [("adaptive_learned", 4), ("adaptive_learned_shuffled", 4)]
        results["learned_mapper_sha256"] = checksum(args.learned_mapper)
    if args.rebudget_trained:
        if not args.learned_mapper:
            p.error("--rebudget-trained requires --learned-mapper")
        variants += [("adaptive_learned_rebudgeted",4),("adaptive_learned_rebudgeted_shuffled",4)]
    if args.prior_mapper:
        variants += [("adaptive_prior",4),("adaptive_prior_shuffled",4)]
        results["prior_mapper_sha256"]=checksum(args.prior_mapper)
    if args.modes:
        available = dict(variants)
        if len(args.modes) != len(set(args.modes)) or not set(args.modes) <= available.keys():
            p.error("unknown or duplicate mode")
        variants = [(name, available[name]) for name in args.modes]
    for name, bits in variants:
        started = time.monotonic()
        torch.manual_seed(args.seed)
        q = None
        fitted = None
        activation_ranges = None
        logit_records = {}
        if name != "direct_fp32":
            q = MCAQYOLO(str(args.weights), device="cpu", smooth_transitions=False,
                         target_bits=bits or 4, allocation_policy="adaptive" if name.startswith("adaptive") else "uniform").float().eval()
            if name.startswith(("adaptive_learned","adaptive_prior")):
                path=args.learned_mapper if name.startswith("adaptive_learned") else args.prior_mapper
                q.bit_mapper.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            if bits is not None:
                # Fit only on detached complexity values from the disjoint
                # calibration prefix, with quantization disabled for this pass.
                if name.startswith("adaptive_bias") or "_rebudgeted" in name:
                    fit_used, samples = [], {}
                    for i, batch in enumerate(loader(args.calibration_images)):
                        if i >= args.calibration_count:
                            break
                        fit_used.extend(int(Path(f).stem) for f in batch["im_file"])
                        _, aux = q(batch["img"].float()/255., quantize=False)
                        for level, value in logits_by_level(q, aux).items():
                            samples.setdefault(level, []).append(value)
                    if fit_used != cal_ids:
                        raise ValueError("mapper calibration IDs differ")
                    logits = {k:torch.cat(vals) for k, vals in samples.items()}
                    delta, achieved = fit_bias(logits, target=4.)
                    q.bit_mapper.mapping_network[-2].bias.add_(delta)
                    fitted = dict(ids=fit_used, bias_offset=delta, fitted_policy_mean=achieved,
                                  before=summarize(logits), after=summarize({k:x+delta for k,x in logits.items()}))
                # InfiniteDataLoader retains its iterator after early termination.
                # A fresh loader per arm guarantees the identical prefix. Verify
                # actual IDs rather than just reading the expected dataset order.
                used = []
                def checked_calibration():
                    for batch in loader(args.calibration_images):
                        used.extend(int(Path(f).stem) for f in batch["im_file"])
                        yield batch
                if args.activation_calibration == "ema":
                    assert q.calibrate(checked_calibration(), num_images=args.calibration_count) == len(cal_ids)
                    activation_ranges = summarize_calibration(q)
                else:
                    images=[]
                    for batch in checked_calibration():
                        images.append(batch["img"].float()/255.)
                        if len(images) == args.calibration_count:
                            break
                    activation_ranges=calibrate_static_envelope(q, images)
                if used != cal_ids:
                    raise ValueError("observed calibration IDs differ from declared prefix")
        detections, targets, sizes, records = [], [], [], []
        diag = BitDiagnostics()
        max_diff = 0.
        seen = []
        hash_stream = sha256()
        for batch in val:
            iid = int(Path(batch["im_file"][0]).stem)
            seen.append(iid)
            x = batch["img"].float() / 255.
            hash_stream.update(sha256(x.numpy().tobytes()).digest())
            assert tuple(x.shape) == (1,3,640,640)
            if q is None:
                raw = reference(x)
            else:
                if name.endswith("_shuffled"):
                    (raw_ref, aux_ref), (raw, aux) = q.paired_shuffle_forward(x)
                    for a,b in zip(aux_ref["bit_map"], aux["bit_map"]):
                        assert torch.equal(a.flatten().sort().values,b.flatten().sort().values)
                    diagnostic_aux=aux_ref
                else:
                    raw, aux = q(x, quantize=bits is not None)
                    diagnostic_aux=aux
                if name.startswith("adaptive"):
                    for k,value in logits_by_level(q, diagnostic_aux).items():
                        logit_records.setdefault(k, []).append(value)
                if bits is not None:
                    diag.update(aux)
                else:
                    max_diff = max(max_diff, float((raw[0] - reference(x)[0]).abs().max()))
            d = v.postprocess(raw)[0]
            boxes = d["bboxes"].clone()
            size = batch["ori_shape"][0]
            scale_boxes(x.shape[-2:], boxes, size, ratio_pad=batch["ratio_pad"][0])
            mask = (boxes[:,2:] > boxes[:,:2]).all(dim=1)
            det = torch.cat((boxes, d["conf"][:,None], d["cls"][:,None]),1)[mask]
            detections.append(det)
            targets.append(ground_truth(batch))
            sizes.append(size)
            for x1,y1,x2,y2,conf,cls in det.tolist():
                records.append(dict(image_id=iid, category_id=cat_ids[int(cls)], score=conf,
                                    bbox=[x1,y1,x2-x1,y2-y1]))
        assert seen == ids
        prediction_hash=None
        if args.save_predictions:
            prediction_path=args.out/f"{name}_predictions.json"
            prediction_path.write_text(json.dumps(records,separators=(",",":"))+"\n")
            prediction_hash=checksum(prediction_path)
        original = official_scores(coco, records, ids)
        converted = evaluate_detections(detections, targets, sizes, protocol="coco_bbox")
        diagnostics = diag.result(target=bits)
        hist = Counter()
        for level in diagnostics.get("levels", {}).values():
            hist.update(level["histogram"])
        results["modes"][name] = dict(official=original, converted_yolo={k:converted[k] for k in ("mAP50","mAP50_95")},
            input_digest_sha256=hash_stream.hexdigest(), observed_calibration_ids=used if bits is not None else [],
            detections=len(records), converted_targets=sum(len(t) for t in targets),
            raw_max_abs_vs_direct=max_diff if name=="repo_fp32_bypass" else None,
            tile_histogram=dict(hist), bit_diagnostics=diagnostics, mapper_calibration=fitted,
            activation_ranges=activation_ranges, prediction_sha256=prediction_hash, elapsed_seconds=time.monotonic()-started,
            validation_logits=summarize({k:torch.cat(v) for k,v in logit_records.items()}))
        (args.out/"results.json").write_text(json.dumps(results, indent=2)+"\n")
        print(name, original, dict(hist), flush=True)
    if len({m["input_digest_sha256"] for m in results["modes"].values()}) != 1:
        raise ValueError("preprocessed inputs differ between arms")
    return results


if __name__ == "__main__":
    main()
