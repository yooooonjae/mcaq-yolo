"""Offset selection regression tests using a tiny local archive; no network."""
import json
import zipfile

from PIL import Image
import pytest

from mcaq_yolo.scripts import pretrained_coco_inputs as prep


def test_deterministic_disjoint_offset_and_zero_offset_compatibility(tmp_path, monkeypatch):
    # Use reverse-ordered synthetic archive records to ensure the selector sorts
    # numeric image IDs; downloadable image bytes are stubbed locally.
    archive = tmp_path / "archive.zip"
    source = dict(images=[dict(id=i, file_name=f"{i:012}.jpg", width=2, height=2, license=1)
                          for i in range(5000, 0, -1)],
                  categories=[dict(id=i, name=f"category{i}") for i in range(1,81)],
                  annotations=[])
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(prep.LABEL_MEMBER, json.dumps(source))

    def fake_fetch(url, dest):
        id_ = int(dest.stem)
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (2, 2), color=(id_ % 256, id_ // 256, 0)).save(dest, format="PNG")

    monkeypatch.setattr(prep, "fetch", fake_fetch)
    first = tmp_path / "first"
    heldout = tmp_path / "heldout"
    prep.prepare(archive, first, count=2, workers=1)
    prep.prepare(archive, heldout, count=2, workers=1, offset=500)
    a = json.loads((first / "manifest.json").read_text())
    b = json.loads((heldout / "manifest.json").read_text())
    assert "selection_offset" not in a
    assert a["selection"].startswith("lowest image_id")
    assert b["selection_offset"] == 500
    assert "501–502" in b["selection"]
    assert [img["image_id"] for img in a["images"]] == [1,2]
    assert [img["image_id"] for img in b["images"]] == [501,502]
    assert not {x["image_sha256"] for x in a["images"]} & {x["image_sha256"] for x in b["images"]}


@pytest.mark.parametrize("offset,count", [(-1,1), (5000,1), (4999,2), (0,0), (1,5000)])
def test_invalid_offset_count_rejected_before_io(tmp_path, offset, count):
    with pytest.raises(ValueError, match="offset"):
        prep.prepare(tmp_path/"absent.zip", tmp_path/"output", count=count, offset=offset)
    assert not (tmp_path/"output").exists()
