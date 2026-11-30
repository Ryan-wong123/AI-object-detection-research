"""L3 crop classifier on synthetic features: labels, train-only fit, scores in the H3 format."""

import numpy as np
import pytest

from inlayfake.eval.forensic_origin import modes_for, object_scores
from inlayfake.forensics.crop_classifier import fit, label_for, score_rows


def test_label_rules():
    assert label_for("ai_inserted", "C4", False) == 1
    assert label_for("photographed", "C2", False) == 0
    assert label_for("real_pasted", "C3", False) is None  # only the paste variant uses pastes
    assert label_for("real_pasted", "C3", True) == 0
    assert label_for("photographed", "C0", True) is None  # original bytes, not the benchmark
    assert label_for("mixed", "C4", True) is None


def _obj(rng, split, origin, cond, shift, i):
    f = rng.normal(size=8).astype(np.float32)
    f[0] += shift
    f /= np.linalg.norm(f)
    return {
        "image_id": f"{i}__{cond}",
        "source_id": i,
        "split": split,
        "condition": cond,
        "generator": None,
        "level": "instance",
        "instance_id": f"x{i}",
        "category": "cup",
        "origin": origin,
        "area": 10,
        "visible_fraction": 1.0,
        "feature": f,
    }


def test_fit_separates_and_scores_roundtrip_through_h3_objects():
    rng = np.random.default_rng(0)
    objs = []
    for i in range(120):
        split = ("train", "val", "test")[i % 3]
        objs.append(_obj(rng, split, "ai_inserted", "C4", 3.0, i))
        objs.append(_obj(rng, split, "photographed", "C1", -3.0, i))
        objs.append(_obj(rng, split, "real_pasted", "C3", -3.0, i))
    m = fit(objs, False, [0.1, 1.0], seed=0)
    assert m["val_auroc"] > 0.95 and m["n_train"] == 80  # pastes unused: 40 AI + 40 real
    assert fit(objs, True, [1.0], seed=0)["n_train"] == 120
    rows = score_rows(objs, m)
    assert sum(r["level"] == "image" for r in rows) == len({o["image_id"] for o in objs})
    assert set(modes_for("crop_cls_paste")) == {"crop"}
    scored = object_scores(rows, "crop_cls")
    test = [o for o in scored if o["split"] == "test"]
    ai = [o["scores"]["crop"] for o in test if o["label"] == 1]
    real = [o["scores"]["crop"] for o in test if o["label"] == 0]
    assert min(ai) > max(real) - 1.0 and np.mean(ai) > np.mean(real)


def test_fit_uses_train_only():
    rng = np.random.default_rng(1)
    objs = [_obj(rng, "val", "ai_inserted", "C4", 3.0, i) for i in range(5)]
    objs += [_obj(rng, "val", "photographed", "C1", -3.0, i) for i in range(5)]
    try:
        fit(objs, False, [1.0], seed=0)
    except SystemExit:
        return
    raise AssertionError("fit must refuse when the train split is empty")


def test_edit_box_row_matches_object_logit_and_h3_modes():
    from inlayfake.stages.cropcls import edit_box_row

    rng = np.random.default_rng(0)
    model = {"w": rng.normal(size=8).astype(np.float32), "b": 0.3}
    f = rng.normal(size=8).astype(np.float32) * 5  # unnormalised, like a CLIP output
    row = edit_box_row({"image_id": "x"}, [1, 2, 3, 4], f, model)
    z = float(f / np.linalg.norm(f) @ model["w"] + model["b"])
    assert row["level"] == "edit_box" and row["scores"]["crop_logit"] == pytest.approx(z)
    for method in ("crop_cls", "crop_cls_paste"):
        assert modes_for(method) == {"crop": ("instance", "crop_logit")}  # key the box row carries
