"""Stage `cropcls`: the L3 crop classifier (forensics/crop_classifier.py), CPU only.

Needs the ``forensics`` stage's UnivFD pass first (its saved CLIP features). Writes, per variant,
runs/<run>/forensics/<variant>.jsonl (scores of every object) and <variant>_model.json (weights'
summary: chosen C, val AUROC, training counts). Idempotent: refits and rewrites (seconds).
"""

from __future__ import annotations

import json

import numpy as np

from inlayfake.forensics.crop_classifier import VARIANTS, fit, load_objects, score_rows
from inlayfake.runlog import write_run_info
from inlayfake.stages.common import run_dir


def run(cfg: dict) -> dict:
    ccfg = cfg.get("cropcls", {})
    c_grid = ccfg.get("c_grid", [0.01, 0.1, 1.0, 10.0])
    seed = int(cfg.get("seed", 0))
    fdir = run_dir(cfg) / "forensics"
    if not (fdir / "univfd.jsonl").exists():
        raise SystemExit(f"run `forensics` with univfd first: {fdir / 'univfd.jsonl'} is missing")
    objs = load_objects(fdir)
    summary = {}
    for name in ccfg.get("variants", list(VARIANTS)):
        model = fit(objs, VARIANTS[name], c_grid, seed)
        rows = score_rows(objs, model)
        (fdir / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )
        np.savez(fdir / f"{name}_weights.npz", w=model["w"], b=model["b"])  # for `compose`
        info = {k: v for k, v in model.items() if k != "w"}
        info["feature_dim"] = int(np.size(model["w"]))
        (fdir / f"{name}_model.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        summary[name] = info
    write_run_info(run_dir(cfg), "cropcls", cfg, {"variants": summary})
    return summary
