"""Composed systems (detector -> origin score on the predicted box), CPU only (Task 4, 2026-11-27).

    python scripts/evaluate_compose.py configs/task3_detection_natural.yaml

Needs `detect`, `cropcls` (the L3 weights) and `compose` (CLIP features at the predicted boxes).
Per detector and origin scorer: Platt calibration of the L3 logit fitted on **val** detections
that find a photographed or AI object, abstention threshold on val (largest coverage with
selective risk <= compose.risk_target), then on **test**: joint origin-aware AP, and over the
detections that find an object: AUROC, ECE, Brier, AURC, coverage, selective risk, share of
photographed objects called AI and of AI objects called AI (with and without abstention).
`prior` is the no-origin-information baseline: every detection gets the val share of AI objects.
Writes runs/<run>/tables/composed.csv and composed_risk_coverage.csv.
"""

from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np

from inlayfake.cli import full_speed_in_background
from inlayfake.config import load_config
from inlayfake.eval.bootstrap import grouped_bootstrap_fn, grouped_mean_ci
from inlayfake.eval.calibration import conf_for_risk, platt_apply, platt_fit, risk_coverage
from inlayfake.eval.composed import calibration_summary, label_predictions
from inlayfake.eval.joint_ap import joint_ap
from inlayfake.runlog import write_run_info
from inlayfake.stages.common import load_coco, load_records, run_dir
from inlayfake.stages.compose import kept_detections
from inlayfake.stages.detect import load_detections
from inlayfake.stages.evaluate import _write_csv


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


def main() -> int:
    cfg = load_config(sys.argv[1])
    full_speed_in_background()
    rng = np.random.default_rng(cfg["seed"])
    rd, ccfg, ecfg = run_dir(cfg), cfg["compose"], cfg["eval"]
    iou_thr, op = ecfg["iou_threshold"], ecfg["recall_score"]
    n_boot = ecfg.get("ap_bootstrap", 0)
    bins = ecfg.get("ece_bins", 15)
    cats = sorted(load_coco(cfg).cat_id)
    recs = [
        r
        for r in load_records(cfg)
        if r.split in ("val", "test") and r.condition.value in ccfg["conditions"]
    ]
    by_split = {s: [r for r in recs if r.split == s] for s in ("val", "test")}
    rows, curves = [], []
    for name in cfg["detect"]["detectors"]:
        dets = load_detections(cfg, name)
        for scorer in ccfg.get("scorers", cfg.get("cropcls", {}).get("variants", [])) + ["prior"]:
            if scorer == "prior":
                weights = {"w": np.zeros(768, np.float32), "b": 0.0}
            else:
                z = np.load(rd / "forensics" / f"{scorer}_weights.npz")
                weights = {"w": z["w"], "b": float(z["b"])}
            preds = load_scores(rd, name, recs, ccfg, dets, weights)
            matched = {
                s: {
                    r.image_id: label_predictions(r, preds[r.image_id], iou_thr, op)
                    for r in by_split[s]
                }
                for s in by_split
            }
            vz = np.array([d["z"] for ms in matched["val"].values() for d in ms])
            vy = np.array([d["y"] for ms in matched["val"].values() for d in ms])
            if scorer == "prior":
                a, b = 0.0, float(np.log(vy.mean() / (1 - vy.mean())))
            else:
                a, b = platt_fit(vz, vy)
            for ds in preds.values():
                for d in ds:
                    d["p_ai"] = float(platt_apply(d["z"], a, b))
            vp = platt_apply(vz, a, b)
            vconf, verr = np.maximum(vp, 1 - vp), ((vp >= 0.5).astype(int) != vy).astype(float)
            tau = conf_for_risk(vconf, verr, ccfg["risk_target"])
            print(f"[compose] {name} / {scorer}", flush=True)
            ap = joint_ap(
                by_split["test"],
                {r.image_id: preds[r.image_id] for r in by_split["test"]},
                cats,
                n_boot,
                rng,
            )
            groups = defaultdict(list)
            srcs = {r.image_id: r.source_id for r in by_split["test"]}
            for iid, ms in matched["test"].items():
                for d in ms:
                    p = float(platt_apply(d["z"], a, b))
                    groups[srcs[iid]].append((p, d["y"], float(d["origin"] == "real_pasted")))

            def pooled(gs, key):
                arr = np.array([t for g in gs for t in g], float).reshape(-1, 3)
                return calibration_summary(arr[:, 0], arr[:, 1].astype(int), bins)[key]

            row = {
                "detector": name,
                "scorer": scorer,
                "platt_a": a,
                "platt_b": b,
                "abstain_conf_val": tau,
                "n_matched_val": len(vy),
                "n_matched_test": sum(len(g) for g in groups.values()),
                "n_ai_test": int(sum(t[1] for g in groups.values() for t in g)),
                "n_pasted_test": int(sum(t[2] for g in groups.values() for t in g)),
            } | ap
            for key in ("auroc", "ece", "brier", "aurc"):
                p_, lo, hi = grouped_bootstrap_fn(
                    groups, lambda gs, k=key: pooled(gs, k), n=1000, rng=rng
                )
                row |= {key: p_, f"{key}_lo": lo, f"{key}_hi": hi}
            stats = {
                k: defaultdict(list)
                for k in (
                    "cov",
                    "risk",
                    "fa",
                    "ai_hit",
                    "fa_abs",
                    "ai_hit_abs",
                    "fa_pasted",
                    "fa_photo",
                )
            }
            for src, g in groups.items():
                for p, y, pasted in g:
                    conf, call_ai = max(p, 1 - p), p >= 0.5
                    kept = conf >= tau
                    stats["cov"][src].append(float(kept))
                    if kept:
                        stats["risk"][src].append(float(call_ai != bool(y)))
                    (stats["fa"] if y == 0 else stats["ai_hit"])[src].append(float(call_ai))
                    if y == 0:
                        stats["fa_pasted" if pasted else "fa_photo"][src].append(float(call_ai))
                    (stats["fa_abs"] if y == 0 else stats["ai_hit_abs"])[src].append(
                        float(call_ai and kept)
                    )
            for k, g in stats.items():
                p_, lo, hi = grouped_mean_ci(g, n=1000, rng=rng)
                row |= {k: p_, f"{k}_lo": lo, f"{k}_hi": hi}
            rows.append(row)
            tp = np.array([t[0] for g in groups.values() for t in g])
            ty = np.array([t[1] for g in groups.values() for t in g])
            cov, risk = risk_coverage(
                np.maximum(tp, 1 - tp), ((tp >= 0.5).astype(int) != ty).astype(float)
            )
            step = max(len(cov) // 100, 1)
            curves += [
                {"detector": name, "scorer": scorer, "coverage": float(c), "risk": float(r)}
                for c, r in zip(cov[::step], risk[::step], strict=True)
            ]
    _write_csv(rows, rd / "tables" / "composed.csv")
    _write_csv(curves, rd / "tables" / "composed_risk_coverage.csv")
    write_run_info(rd, "evaluate_compose", cfg, {"rows": len(rows)})
    print(f"wrote {rd / 'tables' / 'composed.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
