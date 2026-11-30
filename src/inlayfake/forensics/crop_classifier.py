"""L3 crop classifier (ARCHITECTURE.md §3.7): frozen CLIP ViT-L/14 features of object crops
(saved by the UnivFD pass, ``forensics/univfd_features``) + logistic regression.

Training data is the **train** split only (golden rules 5 and 6): positives are AI-inserted objects
(C4), negatives are photographed objects of C1–C4. Variant ``paste`` also uses the real objects
pasted in C3 as negatives, so the classifier is asked to separate AI generation from plain
compositing (the control that H3 found the other methods fail). C0 is left out (original bytes, not
the benchmark encoding) and so are mixed/modified objects, as in ``eval/forensic_origin.py``.
The regularisation C is chosen on **val** AUROC; the final fit uses train only, so val stays free
for the thresholds that ``evaluate`` fits. Scores of every split are written as
``<method>.jsonl`` in the same row format as the other methods, so H3 evaluation needs no new code.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from inlayfake.eval.forensic_origin import CONDITIONS, negative_kind
from inlayfake.eval.origin import auroc

VARIANTS = {"crop_cls": False, "crop_cls_paste": True}  # method name -> pasted objects as negatives


def label_for(origin: str, condition: str, with_pasted: bool) -> int | None:
    """1 = AI-inserted, 0 = negative, None = not used for fitting or scoring the metric."""
    if condition not in CONDITIONS:
        return None
    if origin == "ai_inserted":
        return 1
    kind = negative_kind(origin, condition)
    if kind is None or (kind == "pasted (C3)" and not with_pasted):
        return None
    return 0


def load_objects(fdir: Path) -> list[dict]:
    """Every instance row of univfd.jsonl with its CLIP feature (L2-normalised, float32)."""
    feat_dir = fdir / "univfd_features"
    objs, cache = [], {}
    for line in (fdir / "univfd.jsonl").open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["level"] != "instance":
            continue
        iid = r["image_id"]
        if iid not in cache:
            z = np.load(feat_dir / f"{iid}.npz")
            cache = {iid: {k: f for k, f in zip(z["ids"].tolist(), z["features"], strict=True)}}
        f = cache[iid][r["instance_id"]].astype(np.float32)
        objs.append(r | {"feature": f / max(float(np.linalg.norm(f)), 1e-8)})
    return objs


def fit(objs: list[dict], with_pasted: bool, c_grid: list[float], seed: int) -> dict:
    """Logistic regression on train; C by val AUROC. Returns weights and the fit summary."""
    from sklearn.linear_model import LogisticRegression

    def xy(split):
        sel = [(o, label_for(o["origin"], o["condition"], with_pasted)) for o in objs]
        sel = [(o, y) for o, y in sel if y is not None and o["split"] == split]
        if not sel:
            return np.zeros((0, 1), np.float32), np.zeros(0, int)
        return np.stack([o["feature"] for o, _ in sel]), np.array([y for _, y in sel])

    xt, yt = xy("train")
    xv, yv = xy("val")
    if yt.sum() == 0 or yt.sum() == len(yt):
        raise SystemExit("crop classifier: train split needs both AI and negative objects")
    best = None
    for c in c_grid:
        clf = LogisticRegression(
            C=c, class_weight="balanced", max_iter=2000, random_state=seed
        ).fit(xt, yt)
        s = xv @ clf.coef_[0] + clf.intercept_[0] if len(yv) else np.zeros(0)
        a = auroc(s[yv == 1], s[yv == 0]) if len(yv) and 0 < yv.sum() < len(yv) else float("nan")
        if best is None or (a == a and a > best[0]) or best[0] != best[0]:
            best = (a, c, clf)
    val_auc, c, clf = best
    return {
        "w": clf.coef_[0].astype(np.float32),
        "b": float(clf.intercept_[0]),
        "C": c,
        "val_auroc": val_auc,
        "n_train": int(len(yt)),
        "n_train_ai": int(yt.sum()),
        "n_val": int(len(yv)),
    }


def score_rows(objs: list[dict], model: dict) -> list[dict]:
    """Rows in the forensics JSONL format: an empty image row per image, then instance rows."""
    rows, seen = [], set()
    for o in objs:
        base = {k: o[k] for k in ("image_id", "source_id", "split", "condition", "generator")}
        if o["image_id"] not in seen:
            seen.add(o["image_id"])
            rows.append(base | {"level": "image", "scores": {}})
        z = float(o["feature"] @ model["w"] + model["b"])
        keep = {k: o[k] for k in ("level", "instance_id", "category", "origin", "area")}
        rows.append(
            base | keep | {"visible_fraction": o["visible_fraction"], "scores": {"crop_logit": z}}
        )
    return rows
