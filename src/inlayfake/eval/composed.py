"""Composed systems (detector → origin score on the predicted box): matching and metrics.

``label_predictions`` gives each detection above the operating score the origin of the ground-truth
object it finds (one-to-one, highest score first: same class, IoU >= threshold, best IoU among the
objects still free). Detections that find nothing, or only a mixed/modified object, have no origin
label and are left out of the calibration and selective-prediction metrics (they are still in the
joint AP, where they are false positives). Real pasted objects count as photographed.
"""

from __future__ import annotations

import numpy as np

from inlayfake.edit.placement import iou
from inlayfake.eval.calibration import aurc, brier, ece
from inlayfake.eval.joint_ap import AI, PHOTO
from inlayfake.eval.origin import auroc


def label_predictions(record, preds: list[dict], iou_thr: float, min_score: float) -> list[dict]:
    """The detections with score >= min_score that find a photographed or AI object, with the
    origin label ``y`` (1 = AI) added."""
    free = [
        i
        for i in record.instances
        if not i.iscrowd and i.origin.value in (AI | PHOTO) and i.category
    ]
    out = []
    for d in sorted((p for p in preds if p["score"] >= min_score), key=lambda p: -p["score"]):
        best, best_iou = None, iou_thr
        for g in free:
            if g.category == d["category"]:
                v = iou(d["bbox"], g.bbox)
                if v >= best_iou:
                    best, best_iou = g, v
        if best is not None:
            free.remove(best)
            out.append(d | {"y": int(best.origin.value in AI), "origin": best.origin.value})
    return out


def calibration_summary(p, y, bins: int = 15) -> dict[str, float]:
    p, y = np.asarray(p, float), np.asarray(y, int)
    conf, err = np.maximum(p, 1 - p), ((p >= 0.5).astype(int) != y).astype(float)
    return {
        "auroc": auroc(p[y == 1], p[y == 0]),
        "ece": ece(p, y, bins),
        "brier": brier(p, y),
        "aurc": aurc(conf, err),
    }
