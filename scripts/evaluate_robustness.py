"""Robustness (H4, post-processing axis), CPU only (Task 4, 2026-11-27).

    python scripts/evaluate_robustness.py configs/task4_robustness.yaml

Compares the clean test images (run `robustness.clean_config`) with the six derived variants
(`postproc`; run task4_robustness) of the same photographs. Everything that is fitted is fitted on
the **clean val** split and applied unchanged: the direction and thresholds of each forensic score,
the L3 weights, the Platt calibration and the abstention threshold of the composed systems.

  A  detectors: AP on the original (C1) and on the AI-inserted (C4) objects, per variant
  B  forensics: per-object origin metrics of every method and mode (oracle boxes; H3 definitions)
  C  composed systems (detector + L3 on its own boxes): joint AP, ECE, calibrated decisions
     (needs `compose` run on task4_robustness; skipped if its features are missing)

Writes runs/<run>/tables/robust_{detectors,origin,composed}.csv.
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


def variant_of(image_id: str) -> str:
    return image_id.split("__pp-")[1] if "__pp-" in image_id else "none"


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def detectors(cfg, ccfg, recs_clean, recs_d, cats, rng) -> list[dict]:
    n_ap, rows = cfg["eval"].get("ap_bootstrap", 0), []
    subsets = (
        ("original (C1)", "C1", {"photographed"}),
        ("AI-inserted (C4)", "C4", {"ai_inserted"}),
    )
    for name in cfg["detect"]["detectors"]:
        dets_c, dets_d = load_detections(ccfg, name), load_detections(cfg, name)
        for variant in ["none"] + list(cfg["postproc_variants"]):
            for label, cond, origins in subsets:
                if variant == "none":
                    rs, dets = [r for r in recs_clean if r.condition.value == cond], dets_c
                else:
                    rs = [
                        r
                        for r in recs_d
                        if r.condition.value == cond and variant_of(r.image_id) == variant
                    ]
                    dets = dets_d
                print(f"[robust] AP {name} / {variant} / {label}", flush=True)
                m = ap_with_ci(rs, dets, cats, n_ap, rng, origins=origins, desc="AP")
                rows.append(
                    {"detector": name, "variant": variant, "objects": label, "n_images": len(rs)}
                    | m
                )
    return rows


def origin(cfg, ccfg, rng) -> list[dict]:
    fc, fd = run_dir(ccfg) / "forensics", run_dir(cfg) / "forensics"
    n_boot = cfg["eval"]["bootstrap_resamples"]
    keep = (
        "method",
        "mode",
        "variant",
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
    clean_rows, derived_rows = {}, {}
    for m in methods:
        clean_rows[m], derived_rows[m] = read_rows(fc / f"{m}.jsonl"), read_rows(fd / f"{m}.jsonl")
    for scorer in ccfg.get("cropcls", {}).get("variants", []):  # L3: fixed weights, new features
        z = np.load(fc / f"{scorer}_weights.npz")
        model = {"w": z["w"], "b": float(z["b"])}
        clean_rows[scorer] = read_rows(fc / f"{scorer}.jsonl")
        derived_rows[scorer] = score_rows(load_objects(fd), model)
        methods.append(scorer)
    out = []
    for m in methods:
        fit = object_scores(clean_rows[m], m)
        for variant in ["none"] + list(cfg["postproc_variants"]):
            rows = (
                clean_rows[m]
                if variant == "none"
                else [r for r in derived_rows[m] if variant_of(r["image_id"]) == variant]
            )
            objs = object_scores(rows, m)
            print(f"[robust] origin {m} / {variant}", flush=True)
            for r in method_rows(objs, m, n_boot, rng, fit_objs=fit):
                out.append(
                    {k: r.get(k, float("nan")) for k in keep if k != "variant"}
                    | {"variant": variant}
                )
    return [{k: r.get(k) for k in keep} for r in out]


def composed(cfg, ccfg, recs_clean, recs_d, cats, rng) -> list[dict]:
    rd_c, rd_d = run_dir(ccfg), run_dir(cfg)
    comp = ccfg["compose"]
    if not (rd_d / "compose").exists():
        print("[robust] composed systems skipped: run `compose` on the derived images first")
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
        dets_c, dets_d = load_detections(ccfg, name), load_detections(cfg, name)
        for scorer in ccfg["cropcls"]["variants"]:
            z = np.load(rd_c / "forensics" / f"{scorer}_weights.npz")
            weights = {"w": z["w"], "b": float(z["b"])}
            pv = load_scores(rd_c, name, val, comp, dets_c, weights)
            lab = [d for r in val for d in label_predictions(r, pv[r.image_id], iou_thr, op)]
            vz, vy = np.array([d["z"] for d in lab]), np.array([d["y"] for d in lab])
            a, b = platt_fit(vz, vy)
            vp = platt_apply(vz, a, b)
            tau = conf_for_risk(
                np.maximum(vp, 1 - vp),
                ((vp >= 0.5).astype(int) != vy).astype(float),
                comp["risk_target"],
            )
            for variant in ["none"] + list(cfg["postproc_variants"]):
                if variant == "none":
                    rs = [
                        r
                        for r in recs_clean
                        if r.split == "test" and r.condition.value in comp["conditions"]
                    ]
                    rdir, dets = rd_c, dets_c
                else:
                    rs = [r for r in recs_d if variant_of(r.image_id) == variant]
                    rdir, dets = rd_d, dets_d
                print(f"[robust] composed {name} / {scorer} / {variant}", flush=True)
                preds = load_scores(rdir, name, rs, comp, dets, weights)
                for ds in preds.values():
                    for d in ds:
                        d["p_ai"] = float(platt_apply(d["z"], a, b))
                ap = joint_ap(rs, preds, cats, n_boot, rng)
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
                    "variant": variant,
                    "n_matched": len(ys),
                    "n_ai": int(sum(ys)),
                    "ece": ece(ps, ys, bins),
                } | ap
                for k, g in stats.items():
                    p_, lo, hi = grouped_mean_ci(g, n=1000, rng=rng)
                    row |= {k: p_, f"{k}_lo": lo, f"{k}_hi": hi}
                rows.append(row)
    return rows


def main() -> int:
    cfg = load_config(sys.argv[1])
    full_speed_in_background()
    ccfg = load_config(cfg["robustness"]["clean_config"])
    cfg["postproc_variants"] = load_config(cfg["robustness"]["postproc_config"])["postproc"][
        "variants"
    ]
    rng = np.random.default_rng(cfg["seed"])
    cats = sorted(load_coco(cfg).cat_id)
    recs_clean = [
        r
        for r in load_records(ccfg)
        if r.split == "test" and r.condition.value in ("C1", "C2", "C3", "C4")
    ]
    recs_d = load_records(cfg)
    rd = run_dir(cfg)
    tables = {
        "robust_detectors": detectors(cfg, ccfg, recs_clean, recs_d, cats, rng),
        "robust_origin": origin(cfg, ccfg, rng),
        "robust_composed": composed(cfg, ccfg, recs_clean, recs_d, cats, rng),
    }
    for k, rows in tables.items():
        if rows:
            _write_csv(rows, rd / "tables" / f"{k}.csv")
    write_run_info(rd, "evaluate_robustness", cfg, {k: len(v) for k, v in tables.items()})
    print(f"wrote {rd / 'tables'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
