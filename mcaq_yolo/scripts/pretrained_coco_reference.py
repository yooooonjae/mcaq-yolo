"""Run the Ultralytics FP32 reference validator without any MCAQ wrappers."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO, __version__ as ultralytics_version
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.data.converter import coco80_to_coco91_class
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def score_original_coco(annotations: Path, predictions, image_ids):
    coco = COCO(str(annotations))
    if sorted(coco.imgs) != sorted(image_ids):
        raise ValueError("reference validation images differ from original annotations")
    if predictions:
        dt = coco.loadRes(predictions)
    else:
        dt = COCO()
        dt.dataset = dict(images=list(coco.imgs.values()), categories=list(coco.cats.values()), annotations=[])
        dt.createIndex()
    evaluator = COCOeval(coco, dt, "bbox")
    evaluator.params.imgIds = sorted(image_ids)
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    names = ("AP50_95", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
             "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large")
    return {k: (None if v < 0 else float(v)) for k, v in zip(names, evaluator.stats)}


def run(checkpoint: Path, data: Path, output: Path, imgsz=640, threads=2):
    torch.set_num_threads(threads)
    cv2.setNumThreads(0)
    inputs = []
    raw_predictions = []
    actual_shapes = set()
    zero_area_dropped = 0

    class AuditedValidator(DetectionValidator):
        def preprocess(self, batch):
            batch = super().preprocess(batch)
            for i, file in enumerate(batch["im_file"]):
                image = batch["img"][i].contiguous()
                actual_shapes.add(tuple(image.shape))
                inputs.append({"file_name": Path(file).name,
                               "tensor_sha256": hashlib.sha256(image.numpy().tobytes()).hexdigest()})
            return batch

        def update_metrics(self, preds, batch):
            # Preserve native unrounded boxes for original-annotation COCOeval.
            nonlocal zero_area_dropped
            class_map = coco80_to_coco91_class()
            for i, pred in enumerate(preds):
                item = self.scale_preds(pred, self._prepare_batch(i, batch))
                file = Path(batch["im_file"][i])
                for (x1, y1, x2, y2), score, cls in zip(
                        item["bboxes"].tolist(), item["conf"].tolist(), item["cls"].tolist()):
                    if x2 <= x1 or y2 <= y1:
                        zero_area_dropped += 1
                        continue
                    raw_predictions.append({"image_id": int(file.stem),
                                            "category_id": class_map[int(cls)],
                                            "bbox": [x1, y1, x2-x1, y2-y1], "score": score})
            return super().update_metrics(preds, batch)

    output = output.resolve()
    model = YOLO(str(checkpoint))
    args = dict(imgsz=imgsz, batch=1, rect=False, device="cpu", half=False, workers=0,
                conf=.001, iou=.7, max_det=300, augment=False, plots=False,
                agnostic_nms=False, save_json=False, verbose=False)
    metrics = model.val(validator=AuditedValidator, data=str(data), **args,
                        project=str(output.parent / "ultralytics_reference"), name="val", exist_ok=True)
    if actual_shapes != {(3, imgsz, imgsz)}:
        raise RuntimeError(f"unexpected reference input shapes: {actual_shapes}")
    annotations = data.parent / "instances_val2017.json"
    original = score_original_coco(annotations, raw_predictions, [int(Path(x["file_name"]).stem) for x in inputs])
    result = {
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "torch_version": torch.__version__, "ultralytics_version": ultralytics_version,
        "args": args, "torch_cpu_threads": threads,
        "input_shapes": sorted(actual_shapes), "num_images": len(inputs),
        "ultralytics_metrics": {key: float(value) for key, value in metrics.results_dict.items()},
        "tensor_hashes": inputs, "num_prediction_rows": len(raw_predictions),
        "zero_area_clipped_predictions_dropped": zero_area_dropped,
        "annotation_sha256": hashlib.sha256(annotations.read_bytes()).hexdigest(),
        "official_coco_annotation_subset_metrics": original,
    }
    output.write_text(json.dumps(result, indent=2) + "\n")
    output.with_name(output.stem + "_predictions.json").write_text(json.dumps(raw_predictions, separators=(",", ":")))
    print(result["ultralytics_metrics"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    run(args.checkpoint, args.data, args.output, args.imgsz, args.threads)


if __name__ == "__main__":
    main()
