"""COCO AP for ledger ground truth vs detector outputs (pycocotools), with grouped bootstrap."""

from __future__ import annotations

import contextlib
import copy
import io

import numpy as np

from inlayfake.ledger import ImageRecord


def build_coco(
    records: list[ImageRecord],
    dets: dict[str, list[dict]],
    categories: list[str],
    origins: set[str] | None = None,
    drop_origins: set[str] | None = None,
) -> tuple[dict, list[dict]]:
    """GT and result dicts in COCO format. Instances whose origin is not in ``origins`` become
    ignore (crowd) regions, so detecting them is neither rewarded nor penalised. Instances whose
    origin is in ``drop_origins`` are left out of the ground truth (joint origin-aware AP: an object
    of the other origin is a false positive for this origin)."""
    cat_id = {c: i + 1 for i, c in enumerate(categories)}
    images, anns, results = [], [], []
    aid = 1
    for k, r in enumerate(records):
        iid = k + 1
        images.append({"id": iid, "width": r.width, "height": r.height})
        for inst in r.instances:
            if inst.category not in cat_id:
                continue
            if drop_origins and inst.origin.value in drop_origins:
                continue  # not in the ground truth at all: a detection on it is a false positive
            ignore = inst.iscrowd or (origins is not None and inst.origin.value not in origins)
            x, y, w, h = inst.bbox
            anns.append(
                {
                    "id": aid,
                    "image_id": iid,
                    "category_id": cat_id[inst.category],
                    "bbox": [x, y, w, h],
                    "area": w * h,
                    "iscrowd": int(ignore),
                }
            )
            aid += 1
        for reg in r.ignore_regions:
            cat, box = reg["category"], reg["bbox"]
            if cat in cat_id:
                anns.append(
                    {
                        "id": aid,
                        "image_id": iid,
                        "category_id": cat_id[cat],
                        "bbox": box,
                        "area": box[2] * box[3],
                        "iscrowd": 1,
                    }
                )
                aid += 1
        for d in dets.get(r.image_id, []):
            if d["category"] in cat_id:
                results.append(
                    {
                        "image_id": iid,
                        "category_id": cat_id[d["category"]],
                        "bbox": d["bbox"],
                        "score": d["score"],
                    }
                )
    gt = {
        "images": images,
        "annotations": anns,
        "categories": [{"id": i, "name": c} for c, i in cat_id.items()],
    }
    return gt, results


def _evaluated(gt: dict, results: list[dict]):
    """COCOeval after ``evaluate()`` (per image and category), or None without detections."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt
        coco_gt.createIndex()
        if not results:
            return None
        coco_dt = coco_gt.loadRes(results)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.evaluate()
    return ev


def _stats(ev, image_index: list[int] | None = None) -> dict[str, float]:
    """Accumulate + summarize, optionally over a resample of the evaluated images.

    COCOeval matches detections per (category, image), so a bootstrap resample only needs the
    per-image results re-accumulated in the sampled order (duplicates included): the same numbers
    as re-running ``evaluate()`` on duplicated images, about 10x faster (tested).
    """
    if ev is None:
        return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "AR100": 0.0}
    if image_index is not None:
        pe = ev._paramsEval
        n_img, n_area = len(pe.imgIds), len(pe.areaRng)
        sub = copy.copy(ev)
        sub.evalImgs = [
            ev.evalImgs[(k * n_area + a) * n_img + i]
            for k in range(len(pe.catIds))
            for a in range(n_area)
            for i in image_index
        ]
        sub.params, sub._paramsEval = copy.copy(ev.params), copy.copy(pe)
        sub.params.imgIds = sub._paramsEval.imgIds = list(range(len(image_index)))
        ev = sub
    with contextlib.redirect_stdout(io.StringIO()):
        ev.accumulate()
        ev.summarize()
    s = ev.stats
    return {"AP": float(s[0]), "AP50": float(s[1]), "AP75": float(s[2]), "AR100": float(s[8])}


def coco_ap(gt: dict, results: list[dict]) -> dict[str, float]:
    return _stats(_evaluated(gt, results))


def ap_with_ci(
    records: list[ImageRecord],
    dets: dict[str, list[dict]],
    categories: list[str],
    n_boot: int,
    rng: np.random.Generator,
    origins: set[str] | None = None,
    desc: str = "AP bootstrap",
) -> dict[str, float]:
    """AP point estimate plus a 95% CI from resampling source photographs."""
    ev = _evaluated(*build_coco(records, dets, categories, origins))
    out = _stats(ev)
    if n_boot <= 0:
        return out
    by_src: dict = {}
    for k, r in enumerate(records):  # build_coco numbers images by position
        by_src.setdefault(r.source_id, []).append(k)
    keys = list(by_src)
    aps = []
    from tqdm import tqdm

    for _ in tqdm(range(n_boot), desc=desc, leave=False):
        sample = [k for j in rng.integers(len(keys), size=len(keys)) for k in by_src[keys[j]]]
        aps.append(_stats(ev, sample)["AP"])
    # Basic (reverse-percentile) bootstrap interval. COCO AP averages over the categories present,
    # and rare, low-AP categories drop out of some resamples, so resampled APs are biased upward;
    # Task 1 showed the plain percentile interval sitting almost entirely above the point
    # estimate. Reflecting the percentiles around the point estimate corrects that shift.
    q_lo, q_hi = np.percentile(aps, [2.5, 97.5])
    point = out["AP"]
    out["AP_lo"], out["AP_hi"] = float(2 * point - q_hi), float(2 * point - q_lo)
    out["AP_boot_mean"] = float(np.mean(aps))
    return out
