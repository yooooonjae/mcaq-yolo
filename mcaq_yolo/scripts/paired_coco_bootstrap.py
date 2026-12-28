"""Paired image bootstrap of original COCO bbox AP, using cached COCOeval matches.

Resampling preserves whole-image detections/annotations (including crowds),
which are cloned as independent image occurrences. No model retraining or
test-set tuning is performed. The interval is conditional on the evaluated
models and image sample, not a between-training-seed interval.
"""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_records(path, coco):
    data = json.loads(Path(path).read_text())
    if not isinstance(data, list):
        raise ValueError("expected a COCO list of prediction records")
    valid_images, valid_categories = set(coco.imgs), set(coco.cats)
    for row in data:
        if row["image_id"] not in valid_images or row["category_id"] not in valid_categories:
            raise ValueError("unknown image/category in predictions")
        bbox = row["bbox"]
        if len(bbox) != 4 or not np.isfinite(bbox).all() or min(bbox[2:]) <= 0:
            raise ValueError("invalid prediction bounding box")
        if not np.isfinite(row["score"]):
            raise ValueError("nonfinite prediction score")
    if data:
        return coco.loadRes(data)
    # COCO.loadRes indexes anns[0] and cannot load an empty prediction list.
    res = COCO()
    res.dataset = dict(images=copy.deepcopy(list(coco.imgs.values())),
                       categories=copy.deepcopy(list(coco.cats.values())),
                       annotations=[])
    res.createIndex()
    return res


def prepare(coco, result):
    """Cache per-image all-area COCOeval match records, restricted to maxDets=100."""
    ev = COCOeval(coco, result, "bbox")
    ev.params.imgIds = sorted(coco.imgs)
    ev.evaluate()
    ev.accumulate()
    # Compare against the actual original full COCOeval precision tensor.
    all_idx = ev.params.areaRngLbl.index("all")
    max_idx = ev.params.maxDets.index(100)
    official = ev.eval["precision"][:, :, :, all_idx, max_idx]
    valid = official >= 0
    official_ap = np.array([official[0][valid[0]].mean(),
                            official[valid].mean()])
    ni = len(ev.params.imgIds)
    na = len(ev.params.areaRng)
    groups = []
    for k, _ in enumerate(ev.params.catIds):
        offset = (k * na + all_idx) * ni
        cache = []
        for item in ev.evalImgs[offset:offset + ni]:
            if item is None:
                cache.append(None)
                continue
            match = item["dtMatches"][:, :100] != 0
            ignored = item["dtIgnore"][:, :100].astype(bool)
            # Independent image-level boxes already sorted stably by score.
            cache.append((np.asarray(item["dtScores"][:100], dtype=np.float64),
                          match & ~ignored, ~match & ~ignored,
                          int(np.count_nonzero(item["gtIgnore"] == 0))))
        groups.append(cache)
    return dict(image_ids=np.asarray(ev.params.imgIds), category_ids=np.asarray(ev.params.catIds),
                rec_thrs=np.asarray(ev.params.recThrs), groups=groups,
                official_ap=official_ap)


def resampled_ap(prepared, sample):
    """COCOeval AP on a whole-image bootstrap multiset, using cached matches.

    The repeated images are processed in ascending original ID order, as
    if duplicate image copies had consecutive virtual IDs. This preserves
    pycocotools stable descending-score tie handling, including repeated
    image copies. Categories with no nonignored ground truth in a draw are
    omitted exactly as in COCOeval. Results are in [0,1].
    """
    n = len(prepared["image_ids"])
    idx = np.sort(np.asarray(sample, dtype=np.int64))
    if idx.ndim != 1 or len(idx) != n or np.any(idx < 0) or np.any(idx >= n):
        raise ValueError("bootstrap sample must be n valid image indices")
    recalls = prepared["rec_thrs"]
    scores_by_category = []
    for category in prepared["groups"]:
        # Avoid copying detections until the category is known to have positives.
        entries = [category[i] for i in idx if category[i] is not None]
        ngt = sum(e[3] for e in entries)
        if not ngt:
            continue
        entries = [e for e in entries if len(e[0])]
        if not entries:
            scores_by_category.append(np.zeros((10, len(recalls)), dtype=np.float64))
            continue
        score = np.concatenate([e[0] for e in entries])
        order = np.argsort(-score, kind="mergesort")
        tp = np.concatenate([e[1] for e in entries], axis=1)[:, order].cumsum(axis=1, dtype=np.float64)
        fp = np.concatenate([e[2] for e in entries], axis=1)[:, order].cumsum(axis=1, dtype=np.float64)
        rc = tp / ngt
        pr = tp / (tp + fp + np.spacing(1))
        pr = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
        q = np.zeros((pr.shape[0], len(recalls)), dtype=np.float64)
        for t in range(pr.shape[0]):
            inds = np.searchsorted(rc[t], recalls, side="left")
            valid = inds < len(score)
            q[t, valid] = pr[t, inds[valid]]
        scores_by_category.append(q)
    if not scores_by_category:
        raise ValueError("resampled cohort has no nonignored ground truth")
    q = np.stack(scores_by_category)
    return np.array([q[:, 0, :].mean(), q.mean()])


def paired_bootstrap(a, b, reps=200, seed=1729):
    """Return percentile interval for AP(a)-AP(b), in percentage points."""
    if reps < 2:
        raise ValueError("at least two bootstrap replicates")
    if not np.array_equal(a["image_ids"], b["image_ids"]) or not np.array_equal(a["category_ids"], b["category_ids"]):
        raise ValueError("mismatched paired image/category cohorts")
    n = len(a["image_ids"])
    points_a = resampled_ap(a, np.arange(n))
    points_b = resampled_ap(b, np.arange(n))
    np.testing.assert_allclose(points_a, a["official_ap"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(points_b, b["official_ap"], rtol=0, atol=1e-12)
    rng = np.random.default_rng(seed)
    samples = np.stack([rng.integers(n, size=n) for _ in range(reps)])
    differences = np.empty((reps, 2), dtype=np.float64)
    started = time.monotonic()
    for i, sample in enumerate(samples):
        differences[i] = 100 * (resampled_ap(a, sample) - resampled_ap(b, sample))
    quantiles = np.percentile(differences, [2.5, 97.5], axis=0)
    elapsed = time.monotonic() - started
    metric = {}
    for i, name in enumerate(("AP50", "AP50_95")):
        metric[name] = dict(a_ap_percent=float(points_a[i]*100), b_ap_percent=float(points_b[i]*100),
                            point_difference_pp=float((points_a[i]-points_b[i])*100),
                            percentile_95_ci_pp=[float(quantiles[0,i]),float(quantiles[1,i])],
                            bootstrap_std_pp=float(differences[:,i].std(ddof=1)))
    return dict(metrics=metric, reps=int(reps), seed=int(seed), images=int(n),
                bootstrap_index_sha256=hashlib.sha256(samples.astype("<i8").tobytes()).hexdigest(),
                exact_official_point_reproduction=True, elapsed_seconds=elapsed,
                bootstrap_differences_pp=differences.tolist(),
                interpretation="Paired whole-image percentile interval conditional on the fixed models and sampled images; not a training-seed CI or test-set tuning method.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--pred-a", type=Path, required=True)
    p.add_argument("--pred-b", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1729)
    p.add_argument("--reps", type=int, default=200)
    args = p.parse_args(argv)
    coco = COCO(str(args.annotations))
    pa = prepare(coco, load_records(args.pred_a, coco))
    pb = prepare(coco, load_records(args.pred_b, coco))
    report = paired_bootstrap(pa, pb, reps=args.reps, seed=args.seed)
    report.update(annotations_sha256=digest(args.annotations),
                  predictions_a_sha256=digest(args.pred_a),
                  predictions_b_sha256=digest(args.pred_b))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
