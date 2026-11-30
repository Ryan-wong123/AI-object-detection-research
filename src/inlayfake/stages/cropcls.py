"""Stage `cropcls`: the L3 crop classifier (forensics/crop_classifier.py), CPU only.

Needs the ``forensics`` stage's UnivFD pass first (its saved CLIP features). Writes, per variant,
runs/<run>/forensics/<variant>.jsonl (scores of every object) and <variant>_model.json (weights'
summary: chosen C, val AUROC, training counts). Idempotent: refits and rewrites (seconds).

With ``cropcls.edit_box_rows: true`` it also scores the planned edit box of every edited image
(C2 sham, C3 paste, C4 insertion) with each variant -> <variant>__editbox.jsonl, level ``edit_box``,
like the other methods' ``__editbox`` files. This embeds one crop per image with CLIP (GPU or
CPU, resumable); the C2 boxes hold only repainted background, so the share flagged is the L3
edited-background rate.
"""

from __future__ import annotations

import json

import numpy as np

from inlayfake.forensics.crop_classifier import VARIANTS, fit, load_objects, score_rows
from inlayfake.runlog import write_run_info
from inlayfake.stages.common import done_ids, load_records, open_append, run_dir


def edit_box_row(base: dict, box: list[float], feature: np.ndarray, model: dict) -> dict:
    """One ``edit_box`` row: the L3 logit of the (L2-normalised) CLIP feature of the box crop."""
    f = np.asarray(feature, np.float32)
    f = f / max(float(np.linalg.norm(f)), 1e-8)
    z = float(f @ model["w"] + model["b"])
    return base | {"level": "edit_box", "box": box, "scores": {"crop_logit": z}}


def edit_box_rows(cfg: dict, models: dict[str, dict], feature_fn=None) -> dict[str, int]:
    """Write <variant>__editbox.jsonl for every edited image not done yet. ``feature_fn(img, box)``
    returns the CLIP feature of the box crop (default: the UnivFD CLIP backbone, built lazily)."""
    from inlayfake.edit.encode import load_rgb
    from inlayfake.stages.forensics import _base

    fdir = run_dir(cfg) / "forensics"
    expand = cfg["forensics"]["crop_expand"]
    edited = [r for r in load_records(cfg) if r.edit is not None]
    done = set.intersection(*(done_ids(fdir / f"{n}__editbox.jsonl") for n in models))
    todo = [r for r in edited if r.image_id not in done]
    if todo and feature_fn is None:
        from inlayfake.forensics.learned import build_learned, object_crop

        clip = build_learned("univfd", cfg)

        def feature_fn(img, box):
            return clip.features([object_crop(img, box, expand)])[0]

    files = {n: open_append(fdir / f"{n}__editbox.jsonl") for n in models}
    try:
        from tqdm import tqdm

        for rec in tqdm(todo, desc="L3 edit boxes"):
            box = rec.edit.plan_box
            feat = feature_fn(load_rgb(rec.path), box)
            for n, model in models.items():
                files[n].write(json.dumps(edit_box_row(_base(rec), box, feat, model)) + "\n")
    finally:
        for f in files.values():
            f.close()
    return {"edit_boxes_scored": len(todo)}


def run(cfg: dict) -> dict:
    ccfg = cfg.get("cropcls", {})
    c_grid = ccfg.get("c_grid", [0.01, 0.1, 1.0, 10.0])
    seed = int(cfg.get("seed", 0))
    fdir = run_dir(cfg) / "forensics"
    if not (fdir / "univfd.jsonl").exists():
        raise SystemExit(f"run `forensics` with univfd first: {fdir / 'univfd.jsonl'} is missing")
    objs = load_objects(fdir)
    summary, fitted = {}, {}
    for name in ccfg.get("variants", list(VARIANTS)):
        model = fit(objs, VARIANTS[name], c_grid, seed)
        rows = score_rows(objs, model)
        (fdir / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )
        np.savez(fdir / f"{name}_weights.npz", w=model["w"], b=model["b"])  # for `compose`
        fitted[name] = model
        info = {k: v for k, v in model.items() if k != "w"}
        info["feature_dim"] = int(np.size(model["w"]))
        (fdir / f"{name}_model.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        summary[name] = info
    if ccfg.get("edit_box_rows"):
        summary["edit_boxes"] = edit_box_rows(cfg, fitted)
    write_run_info(run_dir(cfg), "cropcls", cfg, {"variants": summary})
    return summary
