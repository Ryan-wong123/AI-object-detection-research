"""Forensic evidence for the origin-aware VLM prompt (H5, Task 4).

Each box handed to the model carries the calibrated probability ``p_ai`` that the object is
AI-inserted, from the composed system of ``stages/compose.py``: the L3 crop classifier on CLIP
features of the *detector's own box*, mapped through a Platt calibration fitted on the **val**
split only (the same fit as ``scripts/evaluate_compose.py``). Evidence is a function of the final
image and a detector's boxes, so golden rule 3 holds.
"""

from __future__ import annotations

import numpy as np

from inlayfake.eval.calibration import platt_apply, platt_fit
from inlayfake.eval.composed import label_predictions
from inlayfake.stages.common import load_records, run_dir
from inlayfake.stages.compose import load_scores
from inlayfake.stages.detect import load_detections


def fit_platt(cfg: dict, detector: str, scorer: str) -> tuple[dict, float, float]:
    """(L3 weights, Platt a, Platt b), fitted on the val split's matched detections."""
    rd, comp = run_dir(cfg), cfg["compose"]
    z = np.load(rd / "forensics" / f"{scorer}_weights.npz")
    weights = {"w": z["w"], "b": float(z["b"])}
    val = [
        r for r in load_records(cfg) if r.split == "val" and r.condition.value in comp["conditions"]
    ]
    scored = load_scores(rd, detector, val, comp, load_detections(cfg, detector), weights)
    lab = [
        d
        for r in val
        for d in label_predictions(
            r, scored[r.image_id], cfg["eval"]["iou_threshold"], cfg["eval"]["recall_score"]
        )
    ]
    a, b = platt_fit(np.array([d["z"] for d in lab]), np.array([d["y"] for d in lab]))
    return weights, a, b


def attach_evidence(boxes: list[dict], scored: list[dict], a: float, b: float) -> list[dict]:
    """Copy of ``boxes`` with ``p_ai`` added from the scored detection with the same class and box
    (the grounding boxes are a subset of the scored detections; coordinates differ by rounding)."""
    out = []
    for box in boxes:
        match = next(
            (
                d
                for d in scored
                if d["category"] == box["category"]
                and all(abs(u - v) < 0.06 for u, v in zip(d["bbox"], box["bbox"], strict=True))
            ),
            None,
        )
        if match is None:
            raise ValueError(f"no scored detection for box {box}")
        out.append(box | {"p_ai": round(float(platt_apply(match["z"], a, b)), 3)})
    return out
