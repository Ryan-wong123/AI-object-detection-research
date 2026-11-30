"""Held-out source domain (H4, Open Images), CPU only (Task 4, 2026-11-30).

    python scripts/evaluate_ood.py configs/task4_openimages.yaml

Compares the COCO test split (run `clean_config`, restricted to the classes that exist in the
Open Images subset) with the Open Images photographs (this config's run), conditions C1-C4. Nothing
is fitted on Open Images: the direction and thresholds of every forensic score, the L3 weights, the
Platt calibration and the abstention threshold all come from the **COCO val** split and are applied
unchanged.

  A  detectors: AP on the original (C1) and on the AI-inserted (C4) objects
  B  forensics: per-object origin metrics of every method and mode (oracle boxes; H3 definitions)
  C  composed systems (detector + L3 on its own boxes): joint AP, ECE, calibrated decisions
     (needs `compose` run on this config; skipped if its features are missing)

Writes runs/<run>/tables/ood_{detectors,origin,composed}.csv. The `domain` column is `coco` or
`openimages`.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from inlayfake.cli import full_speed_in_background
from inlayfake.config import load_config
from inlayfake.eval.bootstrap import grouped_mean_ci
from inlayfake.eval.calibration import conf_for_risk, ece, platt_apply, platt_fit
from inlayfake.eval.coco_ap import ap_with_ci
from inlayfake.eval.composed import label_predictions
from inlayfake.eval.forensic_origin import method_rows, object_scores
from inlayfake.eval.joint_ap import joint_ap
from inlayfake.forensics.crop_classifier import load_objects, score_rows
from inlayfake.runlog import write_run_info
from inlayfake.stages.common import load_coco, load_records, run_dir
from inlayfake.stages.compose import load_scores
from inlayfake.stages.detect import load_detections
from inlayfake.stages.evaluate import _write_csv

DOMAINS = ("coco", "openimages")


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def keep_classes(rows: list[dict], classes: set[str]) -> list[dict]:
    """Image rows stay; instance rows of other classes go (COCO side: only the OI classes)."""
    return [r for r in rows if r["level"] == "image" or r.get("category") in classes]


def detectors(cfg, ccfg, recs_c, recs_o, cat_ids, rng) -> list[dict]:
    n_ap, rows = cfg["eval"].get("ap_bootstrap", 0), []
    subsets = (
        ("original (C1)", "C1", {"photographed"}),
        ("AI-inserted (C4)", "C4", {"ai_inserted"}),
    )
    for name in cfg["detect"]["detectors"]:
        dets = {"coco": load_detections(ccfg, name), "openimages": load_detections(cfg, name)}
        for dom, recs in (("coco", recs_c), ("openimages", recs_o)):
            for label, cond, origins in subsets:
                rs = [r for r in recs if r.condition.value == cond]
                print(f"[ood] AP {name} / {dom} / {label}", flush=True)
                m = ap_with_ci(rs, dets[dom], cat_ids, n_ap, rng, origins=origins, desc="AP")
                rows.append(
                    {"detector": name, "domain": dom, "objects": label, "n_images": len(rs)} | m
                )
    return rows


def origin(cfg, ccfg, classes, rng) -> list[dict]:
    fc, fo = run_dir(ccfg) / "forensics", run_dir(cfg) / "forensics"
    n_boot = cfg["eval"]["bootstrap_resamples"]
    keep = (
        "method",
        "mode",
        "domain",
        "direction",
        "n_pos",
        "n_neg",
        "val_auroc",
        "auroc",
        "auroc_lo",
        "auroc_hi",
        "auroc_vs_pasted",
        "auroc_vs_pasted_lo",
        "auroc_vs_pasted_hi",
        "tpr_at_val_fpr5",
        "tpr_at_val_tpr80",
        "false_accusation",
        "false_accusation_lo",
        "false_accusation_hi",
        "false_accusation pasted (C3)",
    )
    methods = list(ccfg["forensics"]["handcrafted"]) + list(ccfg["forensics"]["run_learned"])
    coco_rows, oi_rows = {}, {}
    for m in methods:
        coco_rows[m], oi_rows[m] = read_rows(fc / f"{m}.jsonl"), read_rows(fo / f"{m}.jsonl")
    for scorer in ccfg.get("cropcls", {}).get("variants", []):  # L3: COCO weights, new features
        z = np.load(fc / f"{scorer}_weights.npz")
        model = {"w": z["w"], "b": float(z["b"])}
        coco_rows[scorer] = read_rows(fc / f"{scorer}.jsonl")
        oi_rows[scorer] = score_rows(load_objects(fo), model)
        methods.append(scorer)
    out = []
    for m in methods:
        fit = object_scores(coco_rows[m], m)  # full COCO val: the fit never sees Open Images
        for dom, rows in (
            ("coco", keep_classes(coco_rows[m], classes)),
            ("openimages", oi_rows[m]),
        ):
            print(f"[ood] origin {m} / {dom}", flush=True)
            for r in method_rows(object_scores(rows, m), m, n_boot, rng, fit_objs=fit):
                out.append(
                    {k: r.get(k, float("nan")) for k in keep if k != "domain"} | {"domain": dom}
                )
    return [{k: r.get(k) for k in keep} for r in out]


def composed(cfg, ccfg, recs_c, recs_o, cat_ids, classes, rng) -> list[dict]:
    rd_c, rd_o = run_dir(ccfg), run_dir(cfg)
    comp = ccfg["compose"]
    if not (rd_o / "compose").exists():
        print("[ood] composed systems skipped: run `compose` on the Open Images config first")
        return []
    iou_thr, op = cfg["eval"]["iou_threshold"], cfg["eval"]["recall_score"]
    n_boot, bins = cfg["eval"].get("ap_bootstrap", 0), cfg["eval"].get("ece_bins", 15)
    val = [
        r
        for r in load_records(ccfg)
        if r.split == "val" and r.condition.value in comp["conditions"]
    ]
    rows = []
    for name in cfg["detect"]["detectors"]:
        dets = {"coco": load_detections(ccfg, name), "openimages": load_detections(cfg, name)}
        for scorer in ccfg["cropcls"]["variants"]:
            z = np.load(rd_c / "forensics" / f"{scorer}_weights.npz")
            weights = {"w": z["w"], "b": float(z["b"])}
            pv = load_scores(rd_c, name, val, comp, dets["coco"], weights)
            lab = [d for r in val for d in label_predictions(r, pv[r.image_id], iou_thr, op)]
            vz, vy = np.array([d["z"] for d in lab]), np.array([d["y"] for d in lab])
            a, b = platt_fit(vz, vy)
            vp = platt_apply(vz, a, b)
            tau = conf_for_risk(
                np.maximum(vp, 1 - vp),
                ((vp >= 0.5).astype(int) != vy).astype(float),
                comp["risk_target"],
            )
            for dom, recs, rdir in (("coco", recs_c, rd_c), ("openimages", recs_o, rd_o)):
                rs = [r for r in recs if r.condition.value in comp["conditions"]]
                print(f"[ood] composed {name} / {scorer} / {dom}", flush=True)
                preds = load_scores(rdir, name, rs, comp, dets[dom], weights)
                for k, ds in preds.items():
                    preds[k] = [d for d in ds if d["category"] in classes]
                    for d in preds[k]:
                        d["p_ai"] = float(platt_apply(d["z"], a, b))
                ap = joint_ap(rs, preds, cat_ids, n_boot, rng)
                stats = {
                    k: defaultdict(list)
                    for k in ("fa_photo", "fa_pasted", "ai_hit", "ai_hit_abs", "cov")
                }
                ps, ys = [], []
                for r in rs:
                    for d in label_predictions(r, preds[r.image_id], iou_thr, op):
                        p, call_ai = d["p_ai"], d["p_ai"] >= 0.5
                        ps.append(p), ys.append(d["y"])
                        kept = max(p, 1 - p) >= tau
                        stats["cov"][r.source_id].append(float(kept))
                        if d["y"] == 1:
                            stats["ai_hit"][r.source_id].append(float(call_ai))
                            stats["ai_hit_abs"][r.source_id].append(float(call_ai and kept))
                        else:
                            key = "fa_pasted" if d["origin"] == "real_pasted" else "fa_photo"
                            stats[key][r.source_id].append(float(call_ai))
                row = {
                    "detector": name,
                    "scorer": scorer,
                    "domain": dom,
                    "n_matched": len(ys),
                    "n_ai": int(sum(ys)),
                    "ece": ece(ps, ys, bins) if ys else float("nan"),
                } | ap
                for k, g in stats.items():
                    p_, lo, hi = grouped_mean_ci(g, n=1000, rng=rng) if g else (float("nan"),) * 3
                    row |= {k: p_, f"{k}_lo": lo, f"{k}_hi": hi}
                rows.append(row)
    return rows


def main() -> int:
    cfg = load_config(sys.argv[1])
    full_speed_in_background()
    ccfg = load_config(cfg["clean_config"])
    rng = np.random.default_rng(cfg["seed"])
    recs_o = [r for r in load_records(cfg) if r.condition.value in ("C1", "C2", "C3", "C4")]
    classes = {
        i.category
        for r in recs_o
        for i in r.instances
        if not i.iscrowd and i.category != "person" and i.origin.value != "real_pasted"
    }
    ids = load_coco(ccfg).cat_id
    cat_ids = sorted(ids[c] for c in classes)
    print(f"[ood] classes: {sorted(classes)}", flush=True)
    recs_c = [
        r
        for r in load_records(ccfg)
        if r.split == "test" and r.condition.value in ("C1", "C2", "C3", "C4")
    ]
    rd = run_dir(cfg)
    tables = {
        "ood_detectors": detectors(cfg, ccfg, recs_c, recs_o, cat_ids, rng),
        "ood_origin": origin(cfg, ccfg, classes, rng),
        "ood_composed": composed(cfg, ccfg, recs_c, recs_o, cat_ids, classes, rng),
    }
    for k, rows in tables.items():
        if rows:
            _write_csv(rows, rd / "tables" / f"{k}.csv")
    write_run_info(
        rd,
        "evaluate_ood",
        cfg,
        {k: len(v) for k, v in tables.items()} | {"classes": sorted(classes)},
    )
    print(f"wrote {rd / 'tables'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
