# Pretrained YOLOv8n on a held-out COCO val2017 subset (CPU)

This is an inference-only public-data diagnostic, not the original PPE experiment.
The detector is an official pretrained YOLOv8n; **no MCAQ-trained weights** are in
this checkpoint. No fitting, optimizer steps, distillation, model selection or QAT.
Point estimates below describe only this fixed 64-image subset; they do not
estimate improvement across datasets, over training seeds, or across all COCO.

## Inputs and licensing

- [Official release checkpoint](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt):
  SHA256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`.
  See [Ultralytics licensing](https://www.ultralytics.com/license).
- **Evaluation:** the 64 lowest numeric image IDs among all 5,000 COCO val2017
  images, selected without reading content, labels, or predictions. Source images
  come from the COCO public S3 bucket. Original instance JSON from the
  [Ultralytics labels archive](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip).
  **444 annotations, four crowd, 62 categories with non-crowd GT**.
  [IDs, image/label hashes and license IDs](evidence/pretrained_cpu/val_manifest.json).
  [COCO terms](https://cocodataset.org/#termsofuse): annotation licensing is
  distinct from the original photographs' individual licenses.
- **Range calibration only:** first 16 numeric image IDs in official [COCO128
  (from COCO train2017)](https://docs.ultralytics.com/datasets/detect/coco128/).
  Archive SHA256 `61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e`.
  These images can overlap the detector's original training data, but none are
  evaluation images. No images, labels, or weights are redistributed here.

## Reproduce

From the repository root on Linux (tested on Python 3.12). Install the CPU wheels
before other dependencies; exact observed package versions are in
[the environment freeze](evidence/pretrained_cpu/requirements-linux-cpu.txt).

```bash
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r docs/evidence/pretrained_cpu/requirements-linux-cpu.txt
mkdir -p inputs
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt -o inputs/yolov8n.pt
curl -fL https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip -o inputs/coco128.zip
sha256sum inputs/yolov8n.pt inputs/coco128.zip  # compare with the release bytes above
unzip -qo inputs/coco128.zip -d inputs
python -m mcaq_yolo.scripts.pretrained_coco_inputs \
  --archive inputs/coco2017labels.zip --output inputs/val --count 64
python -m mcaq_yolo.scripts.pretrained_coco_reference \
  --checkpoint inputs/yolov8n.pt --data inputs/val/data.yaml --output inputs/reference.json
python -m mcaq_yolo.scripts.pretrained_cpu \
  --weights inputs/yolov8n.pt --val inputs/val \
  --calibration-images inputs/coco128/images/train2017 --out outputs/pretrained_cpu
```

Use a fresh input directory, and trust the weights only after verifying their hash.
The dataset preparation script fetches the official labels archive if missing.
Both AP columns below use pycocotools with original crowd flags, annotation
areas, mapped category IDs, and maxDets 100. Confidence floor .001, per-image
class-aware multi-label NMS IoU .7 and cap 300 before the evaluator. Identical
CPU FP32 square 640×640 inputs, RGB, batch one, no augmentation. Raw model
outputs for the independently loaded, unfused Ultralytics detector and repo
FP32 bypass were compared on every image before NMS.

The uniform and adaptive modes apply the repo's activation quantize/dequantize
hooks only to the three backbone outputs (tile grids 8×8, 4×4, 2×2).
All convolution weights and activation storage/compute remain floating point.
No statement about W4/W8, throughput, memory, or native integer kernels follows.
Soft gate disabled in **every** quantized arm (identity multiplier); per-channel
min/max EMA decay .99, same calibration IDs/order/count then frozen separately
per mode. Downstream ranges can differ because earlier activations differ.
Adaptive uses untrained morphology/bit mapping MLPs (seed 42), target 4, allowed
integer widths 2–8, no percentile normalization. The script creates a fresh
calibration loader per quantized arm and verifies the **observed** IDs. Reusing
a partially consumed Ultralytics infinite loader can silently rotate the prefix.

## Independent FP32 reference

Standalone `YOLO(...).val()` with the Ultralytics validator produced 59.70%
AP50 and 44.50% AP50:95 with its native YOLO-label protocol (440 non-crowd
boxes). Scoring that validator's predictions with the **original** COCO
annotations gave **60.57% / 45.22%**. These match the independent direct and
repo bypass paths under the same scoring rules. All 64 input-tensor hashes
matched. Do not subtract metrics across protocols: the native matcher,
interpolation and crowd handling differ. The repo's additional converted-box
COCOeval output is also distinct: conversion lacks crowd flags and original
annotation areas. [Standalone reference](evidence/pretrained_cpu/ultralytics_reference.json).

## Paired results on original COCO annotations

| Arm | AP50 (%) | AP50:95 (%) | Actual element-weighted activation bits |
|---|---:|---:|---:|
| Direct pretrained FP32 | 60.57 | 45.22 | FP32 |
| Repo FP32 bypass | 60.57 | 45.22 | FP32 |
| Uniform4 | 50.91 | 39.20 | 4.00 |
| Uniform8 | 51.30 | 39.28 | 8.00 |
| MCAQ, untrained allocation | 51.30 | 39.28 | 8.00 |

The FP32 bypass matched decoded direct predictions exactly (maximum absolute
difference **0**, all images). The untrained MCAQ policy assigned **8 bits
to every one of 5,376 tiles**, not its 4-bit target. It matched Uniform8's AP
and did not demonstrate a spatial-allocation advantage. The 0.08-point
AP50:95 difference vs Uniform4 compares different bit budgets; it is not
evidence of a benefit from adaptivity. Both uniform modes lost about six AP
points vs FP32 on this subset with this short calibration schedule. The
individual contributions of calibration clipping and rounding were not isolated.

[Full paired outputs: AP by object size, tile histograms, per-level bit means,
actual calibration IDs and input hashes](evidence/pretrained_cpu/results.json).
