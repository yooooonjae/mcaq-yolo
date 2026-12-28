"""Download-free CPU-only matched detector smoke experiment.

Run: python -m mcaq_yolo.scripts.cpu_mini --output-dir outputs/cpu-mini
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import yaml

from ..experiments import main as run_experiments

IMAGE_SIZE = 96
SPLITS = {"train": 12, "val": 6, "test": 6}
DATA_SEED = 20261228
INIT_SEED = 104729
TRAINING_SEEDS = (3, 7, 11)
VARIANTS = ("both", "uniform")


def generate_dataset(root):
    """Make a clean, distinct-split single-class YOLO dataset with exact boxes."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    streams = np.random.SeedSequence(DATA_SEED).spawn(len(SPLITS))
    for (split, count), stream in zip(SPLITS.items(), streams):
        images = root / "images" / split
        labels = root / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        rng = np.random.default_rng(stream)
        for i in range(count):
            # Draw a single foreground rectangle against low/high texture
            # backgrounds. Exact axis-aligned pixel box in every annotation.
            bg = rng.integers(20, 60, (1, 1, 3), dtype=np.uint8)
            noise = rng.integers(0, 8 if i % 2 == 0 else 100,
                                 (IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
            rgb = np.broadcast_to(bg, noise.shape).copy() + noise
            w, h = map(int, rng.integers(18, 45, 2))
            x = int(rng.integers(4, IMAGE_SIZE - w - 3))
            y = int(rng.integers(4, IMAGE_SIZE - h - 3))
            rgb[y:y+h, x:x+w] = rng.integers(180, 250, 3, dtype=np.uint8)
            Image.fromarray(rgb).save(images / f"{i:03}.png")
            box = [(x+w/2)/IMAGE_SIZE, (y+h/2)/IMAGE_SIZE,
                   w/IMAGE_SIZE, h/IMAGE_SIZE]
            (labels / f"{i:03}.txt").write_text(
                "0 " + " ".join(f"{v:.9f}" for v in box) + "\n", encoding="utf-8")
    data_yaml = root / "data.yaml"
    data_yaml.write_text(yaml.safe_dump(dict(path=str(root),
        **{split: f"images/{split}" for split in SPLITS},
        names={0: "rectangle"})), encoding="utf-8")
    return data_yaml


def create_initial_checkpoint(root):
    """Create a fixed, locally initialized one-class YOLOv8n checkpoint."""
    import torch
    from ultralytics import YOLO
    from ..utils.repro import set_global_seed

    set_global_seed(INIT_SEED, deterministic=True)
    # Load the bundled architecture (no pretrained download), then override nc.
    cfg = YOLO("yolov8n.yaml").model.yaml
    cfg["nc"] = 1
    model_yaml = root / "yolov8n.yaml"
    model_yaml.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    set_global_seed(INIT_SEED, deterministic=True)
    model = YOLO(str(model_yaml))
    assert model.model.model[-1].nc == 1
    checkpoint = root / "initial.pt"
    model.save(checkpoint)
    return checkpoint


def mini_config(data_yaml, checkpoint, epochs=5):
    return dict(
        model=dict(name=str(checkpoint), teacher_path=str(checkpoint), num_classes=1),
        data=dict(yaml_path=str(data_yaml), imgsz=IMAGE_SIZE, num_workers=0),
        epochs=epochs, batch_size=4, learning_rate=0.001, device="cpu",
        augmentation=dict(hsv_h=0., hsv_s=0., hsv_v=0., degrees=0., translate=0.,
            scale=0., shear=0., perspective=0., flipud=0., fliplr=0., bgr=0.,
            mosaic=0., mixup=0., cutmix=0., copy_paste=0.),
        curriculum=dict(warmup_epochs=1, transition_epochs=2),
        scheduler=dict(warmup_epochs=0),
        quantization=dict(min_bits=2, max_bits=8, target_bits=4., grid_sizes=[8, 4, 2]),
        distillation=dict(enabled=False), training=dict(amp=False),
        evaluation=dict(protocol="reference_voc"), deterministic=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, help="fresh output directory")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    if args.epochs < 3 or args.threads < 1:
        parser.error("require at least three epochs and one thread")
    import torch
    torch.set_num_threads(args.threads)
    root = Path(args.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=False)
    data_yaml = generate_dataset(root / "synthetic")
    checkpoint = create_initial_checkpoint(root)
    config = root / "mini_config.yaml"
    config.write_text(yaml.safe_dump(mini_config(data_yaml, checkpoint, args.epochs)), encoding="utf-8")
    (root / "experiment_descriptor.json").write_text(json.dumps(dict(
        dataset="procedural rectangles, one class, no external images",
        image_size=IMAGE_SIZE, split_counts=SPLITS, data_seed=DATA_SEED,
        initial_checkpoint_seed=INIT_SEED, training_seeds=TRAINING_SEEDS,
        variants=VARIANTS, epochs=args.epochs, torch_cpu_threads=args.threads,
        initialization="random, one common YOLOv8n one-class checkpoint; no KD",
        limitations="pipeline exercise only; neither historical PPE nor GPU reproduction",
    ), indent=2), encoding="utf-8")
    run_experiments(["--config", str(config), "--output-dir", str(root),
        "--seeds", *map(str, TRAINING_SEEDS), "--variants", *VARIANTS])


if __name__ == "__main__":
    main()
