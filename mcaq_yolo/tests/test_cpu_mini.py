import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import yaml

from mcaq_yolo.scripts.cpu_mini import generate_dataset, SPLITS, IMAGE_SIZE


def test_mini_dataset_distinct_reproducible_and_boxes_exact(tmp_path):
    data_yaml = generate_dataset(tmp_path / "first")
    other = generate_dataset(tmp_path / "second")
    assert yaml.safe_load(data_yaml.read_text())["names"] == {0: "rectangle"}
    seen = set()
    for split, count in SPLITS.items():
        images = sorted((data_yaml.parent / "images" / split).glob("*.png"))
        assert len(images) == count
        for path in images:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest not in seen
            seen.add(digest)
            rel = path.relative_to(data_yaml.parent)
            assert path.read_bytes() == (other.parent / rel).read_bytes()
            label_path = data_yaml.parent / "labels" / split / path.with_suffix(".txt").name
            cls, *box = label_path.read_text().split()
            assert cls == "0"
            cx, cy, w, h = map(float, box)
            image = np.asarray(Image.open(path))
            y, x = np.where(image.min(axis=2) >= 180)
            assert round((cx-w/2)*IMAGE_SIZE) == x.min()
            assert round((cx+w/2)*IMAGE_SIZE) == x.max()+1
            assert round((cy-h/2)*IMAGE_SIZE) == y.min()
            assert round((cy+h/2)*IMAGE_SIZE) == y.max()+1
