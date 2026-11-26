"""Joint origin-aware AP (ARCHITECTURE §3.11 `joint_ap.py`).

A prediction is ``{category, bbox, score, p_ai}``. For origin o in {photographed, ai_inserted} a
prediction is ranked by ``score × p(o)`` (p(photographed) = 1 − p_ai) and counts as a true
positive only if it matches a ground-truth object of origin o (class, IoU >= 0.5): a detection on
an object of the other origin is a false positive of this origin. Real pasted objects count as
photographed (as in the H3 metrics); mixed/modified, unresolved and crowd regions are ignore
regions. The joint AP is the mean over the two origins. CIs: reverse-percentile bootstrap over
source photographs, as in ``coco_ap.ap_with_ci``.
"""

from __future__ import annotations

import numpy as np

from inlayfake.eval.coco_ap import _evaluated, _stats, build_coco
from inlayfake.ledger import ImageRecord

PHOTO = {"photographed", "real_pasted"}
AI = {"ai_inserted"}
OTHER = {"mixed_modified", "unresolved"}
ORIGINS = {"photographed": (PHOTO, AI), "ai_inserted": (AI, PHOTO)}  # (kept, dropped)


def origin_dets(preds: dict[str, list[dict]], origin: str) -> dict[str, list[dict]]:
    out = {}
    for iid, ds in preds.items():
        w = (lambda d: 1.0 - d["p_ai"]) if origin == "photographed" else (lambda d: d["p_ai"])
        out[iid] = [d | {"score": d["score"] * w(d)} for d in ds]
    return out


def joint_ap(
    records: list[ImageRecord],
    preds: dict[str, list[dict]],
    categories: list[str],
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    evs = {}
    for origin, (keep, drop) in ORIGINS.items():
        gt, res = build_coco(
            records,
            origin_dets(preds, origin),
            categories,
            origins=keep,
            drop_origins=drop,
        )
        # instances of ignored origins become crowd regions through ``origins``; the other
        # origin was dropped, so a detection on it stays a false positive
        evs[origin] = _evaluated(gt, res)
    out = {f"AP_{o}": _stats(ev)["AP"] for o, ev in evs.items()}
    out["joint_AP"] = float(np.mean(list(out.values())))
    if n_boot > 0:
        by_src: dict = {}
        for k, r in enumerate(records):
            by_src.setdefault(r.source_id, []).append(k)
        keys = list(by_src)
        boots = {o: [] for o in evs}
        for _ in range(n_boot):
            sample = [k for j in rng.integers(len(keys), size=len(keys)) for k in by_src[keys[j]]]
            for o, ev in evs.items():
                boots[o].append(_stats(ev, sample)["AP"])
        pairs = {f"AP_{o}": (out[f"AP_{o}"], np.array(b)) for o, b in boots.items()}
        pairs["joint_AP"] = (out["joint_AP"], np.mean([b for b in boots.values()], axis=0))
        for name, (point, b) in pairs.items():
            q_lo, q_hi = np.percentile(b, [2.5, 97.5])
            out[f"{name}_lo"], out[f"{name}_hi"] = float(2 * point - q_hi), float(2 * point - q_lo)
    return out
