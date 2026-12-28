import pytest
import torch

pytest.importorskip("pycocotools")
from pycocotools.coco import COCO

from mcaq_yolo.scripts.pretrained_cpu import ground_truth, official_scores


def test_original_box_coordinates_and_empty_detections():
    # 40x80 image -> 64x64 network input by scaling .8 and padding 16 vertically.
    batch = dict(img=torch.zeros(1, 3, 64, 64), ori_shape=[(40, 80)],
                 ratio_pad=[((.8, .8), (0, 16))], bboxes=torch.tensor([[.5,.5,.5,.25]]),
                 cls=torch.tensor([[0.]]))
    torch.testing.assert_close(ground_truth(batch), torch.tensor([[0.,20.,10.,60.,30.]]))
    coco = COCO()
    coco.dataset = dict(images=[dict(id=17, height=40, width=80)],
                        categories=[dict(id=1,name="example")],
                        annotations=[dict(id=3,image_id=17,category_id=1,
                                          area=800,iscrowd=0,bbox=[20,10,40,20])])
    coco.createIndex()
    assert official_scores(coco, [], [17])["AP"] == 0.
    det = [dict(image_id=17, category_id=1, score=.9, bbox=[20,10,40,20])]
    assert official_scores(coco, det, [17])["AP"] == pytest.approx(1.)


def test_checked_in_paired_evidence_matches_protocol():
    import json
    from hashlib import sha256
    from pathlib import Path
    root = Path(__file__).resolve().parents[2] / "docs/evidence/pretrained_cpu"
    result = json.loads((root / "results.json").read_text())
    baseline = json.loads((root / "ultralytics_reference.json").read_text())
    manifest = json.loads((root / "val_manifest.json").read_text())
    assert baseline["checkpoint_sha256"] == result["checkpoint_sha256"]
    assert result["validation_image_ids"] == [i["image_id"] for i in manifest["images"]]
    assert len(result["validation_image_ids"]) == 64
    assert not set(result["validation_image_ids"]) & set(result["calibration_image_ids"])
    expected_inputs = sha256(b"".join(bytes.fromhex(x["tensor_sha256"])
                                      for x in baseline["tensor_hashes"])).hexdigest()
    modes = result["modes"]
    assert set(modes) == {"direct_fp32","repo_fp32_bypass","uniform4","uniform8","adaptive_untrained"}
    assert modes["direct_fp32"]["official"] == modes["repo_fp32_bypass"]["official"]
    assert modes["repo_fp32_bypass"]["raw_max_abs_vs_direct"] == 0
    for name, mode in modes.items():
        assert mode["input_digest_sha256"] == expected_inputs
        if mode["bit_diagnostics"]:
            assert mode["observed_calibration_ids"] == result["calibration_image_ids"]
            assert sum(mode["tile_histogram"].values()) == 64*(64+16+4)
    assert modes["uniform4"]["bit_diagnostics"]["element_mean_bits"] == 4
    assert modes["uniform8"]["bit_diagnostics"]["element_mean_bits"] == 8
