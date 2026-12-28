import copy
import numpy as np
import pytest

pytest.importorskip("pycocotools")
from pycocotools.coco import COCO
from mcaq_yolo.scripts.paired_coco_bootstrap import prepare, resampled_ap, paired_bootstrap


def _coco(dataset):
    obj = COCO()
    obj.dataset = copy.deepcopy(dataset)
    obj.createIndex()
    return obj


def _fixture():
    dataset = dict(info={}, images=[dict(id=i, width=64, height=64) for i in (3, 6, 7)],
                   categories=[dict(id=i, name=str(i)) for i in (1, 2, 4)],
                   annotations=[
                       dict(id=1, image_id=3, category_id=1, bbox=[0, 0, 20, 20], area=400, iscrowd=0),
                       dict(id=2, image_id=6, category_id=1, bbox=[0, 0, 20, 20], area=400, iscrowd=1),
                       dict(id=3, image_id=7, category_id=1, bbox=[0, 0, 20, 20], area=400, iscrowd=0),
                       dict(id=4, image_id=6, category_id=2, bbox=[0, 0, 10, 10], area=100, iscrowd=0)])
    # Ties, a false positive, crowd-matched prediction, and category without GT.
    a = [dict(image_id=3, category_id=1, bbox=[32, 32, 10, 10], score=.8),
         dict(image_id=3, category_id=1, bbox=[0, 0, 20, 20], score=.8),
         dict(image_id=6, category_id=1, bbox=[0, 0, 20, 20], score=.9),
         dict(image_id=7, category_id=1, bbox=[0, 0, 20, 20], score=.8),
         dict(image_id=6, category_id=2, bbox=[0, 0, 10, 10], score=.7),
         dict(image_id=7, category_id=4, bbox=[0, 0, 20, 20], score=.8)]
    b = [a[0], a[2], a[3], a[4], a[5]]
    return dataset, a, b


def _clone(dataset, predictions, indices):
    """Physically duplicate sampled images/GT/predictions, assign virtual IDs."""
    source_ids = [v["id"] for v in dataset["images"]]
    new = dict(info={}, categories=dataset["categories"], images=[], annotations=[])
    detections = []
    for image_id, i in enumerate(sorted(indices), 1):
        src = source_ids[i]
        new["images"].append(dict(id=image_id, width=64, height=64))
        for annotation in dataset["annotations"]:
            if annotation["image_id"] == src:
                new["annotations"].append(dict(annotation, id=len(new["annotations"])+1, image_id=image_id))
        for prediction in predictions:
            if prediction["image_id"] == src:
                detections.append(dict(prediction, image_id=image_id))
    return new, detections


def test_cached_matching_equals_physical_duplicate_and_point():
    dataset, a, _ = _fixture()
    gt = _coco(dataset)
    prep = prepare(gt, gt.loadRes(copy.deepcopy(a)))
    np.testing.assert_allclose(resampled_ap(prep, [0, 1, 2]), prep["official_ap"], atol=1e-12, rtol=0)
    for draw in ([0, 0, 2], [0, 1, 1], [1, 2, 2], [0, 0, 0]):
        new, detections = _clone(dataset, a, draw)
        cloned = _coco(new)
        expected = prepare(cloned, cloned.loadRes(detections))["official_ap"]
        np.testing.assert_allclose(resampled_ap(prep, draw), expected, atol=1e-12, rtol=0)


def test_paired_bootstrap_reproducibility_and_zero_difference():
    dataset, a, b = _fixture()
    gt = _coco(dataset)
    pa = prepare(gt, gt.loadRes(copy.deepcopy(a)))
    pb = prepare(gt, gt.loadRes(copy.deepcopy(b)))
    same = paired_bootstrap(pa, pa, reps=10, seed=1729)
    for metric in same["metrics"].values():
        assert metric["point_difference_pp"] == 0
        assert metric["percentile_95_ci_pp"] == [0, 0]
    first = paired_bootstrap(pa, pb, reps=10, seed=42)
    second = paired_bootstrap(pa, pb, reps=10, seed=42)
    assert first["bootstrap_index_sha256"] == second["bootstrap_index_sha256"]
    assert first["bootstrap_differences_pp"] == second["bootstrap_differences_pp"]
