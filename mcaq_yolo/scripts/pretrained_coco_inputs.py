"""Prepare a deterministic, bounded COCO val2017 subset with archival provenance."""
from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

import yaml

BASE = "https://s3.amazonaws.com/images.cocodataset.org/val2017/"
LABEL_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip"
LABEL_MEMBER = "coco/annotations/instances_val2017.json"


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(url, dest):
    """Download from a fixed data origin; write atomically and fail instead of skipping."""
    if dest.is_file():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
        name = Path(temp.name)
    try:
        subprocess.run(
            ["curl", "--fail", "--location", "--silent", "--show-error",
             "--retry", "3", "--retry-all-errors", "--connect-timeout", "15",
             "--max-time", "90", "--output", str(name), url],
            check=True,
        )
        name.replace(dest)
    finally:
        name.unlink(missing_ok=True)


def prepare(archive: Path, output: Path, count=64, workers=8, offset=0):
    if not 0 <= offset < 5000 or not 1 <= count <= 5000 - offset or not 1 <= workers <= 16:
        raise ValueError("require 0 <= offset < 5000, 1 <= count <= 5000-offset, and workers 1..16")
    if not archive.exists():
        fetch(LABEL_URL, archive)
    output = output.resolve()
    images_dir = output / "images" / "val2017"
    labels_dir = output / "labels" / "val2017"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        source_json = z.read(LABEL_MEMBER)
        source = json.loads(source_json)
        assert len(source["images"]) == 5000
        images = sorted(source["images"], key=lambda img: img["id"])[offset:offset + count]
        ids = {img["id"] for img in images}
        subset = {**source, "images": images,
                  "annotations": [a for a in source["annotations"] if a["image_id"] in ids]}
        archive_names = set(z.namelist())
        categories = sorted(source["categories"], key=lambda c: c["id"])
        names = {i: c["name"] for i, c in enumerate(categories)}
        if len(names) != 80:
            raise ValueError("expected 80 COCO classes")
        for img in images:
            stem = Path(img["file_name"]).stem
            # Ultralytics released detection labels already contain 5 columns.
            member = "coco/labels/val2017/" + stem + ".txt"
            if member in archive_names:
                content = z.read(member)
                if any(len(row.split()) != 5 for row in content.splitlines() if row.strip()):
                    raise ValueError(f"non-bbox YOLO labels: {member}")
            else:
                if any(a["image_id"] == img["id"] and not a["iscrowd"] and a["bbox"][2] > 0
                       and a["bbox"][3] > 0 for a in subset["annotations"]):
                    raise ValueError(f"missing label for positive image {img['id']}")
                content = b""
            (labels_dir / f"{stem}.txt").write_bytes(content)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda img: fetch(BASE + img["file_name"], images_dir / img["file_name"]), images))
    from PIL import Image
    for img in images:
        with Image.open(images_dir / img["file_name"]) as im:
            if im.size != (img["width"], img["height"]):
                raise ValueError(f"wrong image dimensions: {img['file_name']}")
            im.verify()
    json_path = output / "instances_val2017.json"
    json_path.write_text(json.dumps(subset, separators=(",", ":")))
    # A list file rather than directory prevents reruns on a different count
    # from silently including images downloaded by earlier invocations.
    (output / "evaluation.txt").write_text("".join(str(images_dir / img["file_name"]) + "\n" for img in images))
    config = {"path": str(output), "train": None, "val": "evaluation.txt", "names": names}
    (output / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    manifest = {
        "selection": ("lowest image_id values among all 5000 original COCO val2017 images; no label/content screening"
                      if offset == 0 else
                      f"image_id ranks {offset + 1}–{offset + count} (ascending, 1-based) among all 5000 original COCO val2017 images; no label/content screening"),
        **({"selection_offset": offset} if offset else {}),
        "archive_url": LABEL_URL, "archive_sha256": sha256(archive),
        "source_annotation_member": LABEL_MEMBER, "source_annotation_sha256": hashlib.sha256(source_json).hexdigest(),
        "subset_annotation_sha256": sha256(json_path), "image_url_prefix": BASE,
        "image_count": count, "annotations": len(subset["annotations"]),
        "crowd_annotations": sum(bool(a["iscrowd"]) for a in subset["annotations"]),
        "classes_with_non_crowd_annotation": len({a["category_id"] for a in subset["annotations"] if not a["iscrowd"]}),
        "images": [{"image_id": img["id"], "file_name": img["file_name"], "license": img["license"],
                    "image_sha256": sha256(images_dir / img["file_name"]),
                    "label_sha256": sha256(labels_dir / (Path(img["file_name"]).stem + ".txt"))}
                   for img in images],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print({k: v for k, v in manifest.items() if k != "images"})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--offset", type=int, default=0, help="skip the first N images sorted by numeric image_id")
    args = p.parse_args()
    prepare(args.archive, args.output, args.count, args.workers, args.offset)


if __name__ == "__main__":
    main()
