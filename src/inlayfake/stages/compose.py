"""Stage `compose` (ARCHITECTURE §3.8, Task 4): CLIP features of the crops around each detector's
*predicted* boxes, so an origin score can be attached to every detection without a ledger.

For each detector in ``detect.detectors``, each image of the ``compose.splits`` (val: calibration
and thresholds; test: the numbers) in ``compose.conditions`` (C1–C4: C0 is not the benchmark
encoding): the detections with score >= ``compose.min_score``, at most ``compose.max_per_image``
(highest first), are cropped exactly like the L2/L3 object crops (box x ``forensics.crop_expand``,
squared, 224 px) and embedded with the same frozen CLIP ViT-L/14 as UnivFD. Output:
runs/<run>/compose/<detector>/<image_id>.npz (``features`` float16, one row per kept detection, in
detection order). Resumable per image. The model sees only the final image and a detector's boxes
(golden rule 3). The origin scores themselves are computed on the CPU by
``scripts/evaluate_compose.py``, from these features and the L3 weights.
"""

from __future__ import annotations

import time

import numpy as np
from tqdm import tqdm

from inlayfake.edit.encode import load_rgb
from inlayfake.forensics.learned import build_learned, object_crop
from inlayfake.runlog import write_run_info
from inlayfake.stages.common import load_records, run_dir
from inlayfake.stages.detect import load_detections


def kept_detections(dets: list[dict], min_score: float, max_n: int) -> list[dict]:
    keep = [d for d in dets if d["score"] >= min_score]
    return sorted(keep, key=lambda d: -d["score"])[:max_n]


def load_scores(rd, name, recs, ccfg, dets, weights):
    """Detections with the L3 logit (``z``) added, per image id."""
    out = {}
    for rec in recs:
        keep = kept_detections(dets.get(rec.image_id, []), ccfg["min_score"], ccfg["max_per_image"])
        f = np.load(rd / "compose" / name / f"{rec.image_id}.npz")["features"].astype(np.float32)
        assert len(f) == len(keep), (name, rec.image_id)
        f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-8)
        out[rec.image_id] = [
            d | {"z": float(z)} for d, z in zip(keep, f @ weights["w"] + weights["b"], strict=True)
        ]
    return out


def run(cfg: dict) -> dict:
    ccfg = cfg["compose"]
    recs = [
        r
        for r in load_records(cfg)
        if r.split in set(ccfg["splits"]) and r.condition.value in set(ccfg["conditions"])
    ]
    expand = cfg["forensics"]["crop_expand"]
    rd = run_dir(cfg) / "compose"
    model, t0, summary = None, time.time(), {}
    for name in cfg["detect"]["detectors"]:
        dets = load_detections(cfg, name)
        out = rd / name
        out.mkdir(parents=True, exist_ok=True)
        todo = [r for r in recs if not (out / f"{r.image_id}.npz").exists()]
        summary[name] = len(todo)
        for rec in tqdm(todo, desc=f"compose {name}"):
            keep = kept_detections(
                dets.get(rec.image_id, []), ccfg["min_score"], ccfg["max_per_image"]
            )
            if keep:
                if model is None:
                    model = build_learned("univfd", cfg)
                img = load_rgb(rec.path)
                feats = model.features([object_crop(img, d["bbox"], expand) for d in keep])
            else:
                feats = np.zeros((0, 768), np.float32)
            np.savez(out / f"{rec.image_id}.npz", features=feats.astype(np.float16))
    write_run_info(
        run_dir(cfg), "compose", cfg, {"images_processed": summary, "seconds": time.time() - t0}
    )
    return {"images_processed": summary}
