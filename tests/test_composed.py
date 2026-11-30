"""Composed systems: matching, joint AP and calibration on hand-computed examples."""

import numpy as np
import pytest

from inlayfake.eval.calibration import (
    aurc,
    brier,
    conf_for_risk,
    ece,
    platt_apply,
    platt_fit,
    risk_coverage,
)
from inlayfake.eval.composed import label_predictions
from inlayfake.eval.joint_ap import joint_ap
from inlayfake.ledger import Condition, ImageRecord, Instance, Origin


def _rec(image_id, source, insts):
    return ImageRecord(
        image_id=image_id,
        source_id=source,
        condition=Condition.C4,
        path="x.jpg",
        width=100,
        height=100,
        split="test",
        instances=insts,
    )


def _inst(iid, origin, box, cat="cup"):
    return Instance(instance_id=iid, category=cat, bbox=box, origin=origin)


def test_ece_brier_hand_computed():
    p, y = [0.9, 0.9, 0.1, 0.1], [1, 0, 0, 0]
    # bin 0.9: mean p 0.9 vs freq 0.5 -> 0.4 x 2 ; bin 0.1: 0.1 vs 0 -> 0.1 x 2 ; /4
    assert ece(p, y) == pytest.approx((2 * 0.4 + 2 * 0.1) / 4)
    assert brier(p, y) == pytest.approx((0.01 + 0.81 + 0.01 + 0.01) / 4)


def test_risk_coverage_and_threshold():
    conf, err = [0.9, 0.8, 0.7, 0.6], [0, 0, 1, 0]
    cov, risk = risk_coverage(conf, err)
    assert cov.tolist() == [0.25, 0.5, 0.75, 1.0]
    assert risk.tolist() == pytest.approx([0, 0, 1 / 3, 0.25])
    assert aurc(conf, err) == pytest.approx((0 + 0 + 1 / 3 + 0.25) / 4)
    assert conf_for_risk(conf, err, 0.0) == pytest.approx(0.8)  # keep the two clean ones
    assert conf_for_risk(conf, err, 0.3) == pytest.approx(0.6)  # all four: risk 0.25
    assert conf_for_risk([0.9], [1], 0.0) == float("inf")


def test_platt_roundtrip_is_calibrated():
    rng = np.random.default_rng(0)
    z = rng.normal(size=4000) * 3
    y = (rng.random(4000) < 1 / (1 + np.exp(-(0.5 * z - 1)))).astype(int)
    a, b = platt_fit(z, y)
    assert a == pytest.approx(0.5, abs=0.1) and b == pytest.approx(-1, abs=0.15)
    assert ece(platt_apply(z, a, b), y) < 0.03


def test_label_predictions_one_to_one_and_origins():
    r = _rec(
        "i",
        1,
        [
            _inst("a", Origin.AI_INSERTED, [0, 0, 20, 20]),
            _inst("b", Origin.REAL_PASTED, [50, 50, 20, 20]),
            _inst("c", Origin.MIXED_MODIFIED, [0, 60, 20, 20]),
        ],
    )
    preds = [
        {"category": "cup", "bbox": [0, 0, 20, 20], "score": 0.9},
        {"category": "cup", "bbox": [1, 1, 20, 20], "score": 0.8},  # duplicate of a: unmatched
        {"category": "cup", "bbox": [50, 50, 20, 20], "score": 0.7},
        {"category": "cup", "bbox": [0, 60, 20, 20], "score": 0.6},  # finds mixed: no label
        {"category": "dog", "bbox": [0, 0, 20, 20], "score": 0.95},  # wrong class
        {"category": "cup", "bbox": [0, 0, 20, 20], "score": 0.3},  # below the operating score
    ]
    got = label_predictions(r, preds, 0.5, 0.5)
    assert [(g["score"], g["y"]) for g in got] == [(0.9, 1), (0.7, 0)]


def test_joint_ap_needs_the_right_origin():
    recs = [
        _rec(
            "i1",
            1,
            [
                _inst("a", Origin.AI_INSERTED, [0, 0, 20, 20]),
                _inst("b", Origin.PHOTOGRAPHED, [50, 50, 20, 20]),
            ],
        )
    ]
    det = lambda box, p: {"category": "cup", "bbox": box, "score": 0.9, "p_ai": p}  # noqa: E731
    rng = np.random.default_rng(0)
    right = {"i1": [det([0, 0, 20, 20], 1.0), det([50, 50, 20, 20], 0.0)]}
    wrong = {"i1": [det([0, 0, 20, 20], 0.0), det([50, 50, 20, 20], 1.0)]}
    r = joint_ap(recs, right, ["cup"], 0, rng)
    assert r["AP_ai_inserted"] == pytest.approx(1.0) and r["AP_photographed"] == pytest.approx(1.0)
    assert r["joint_AP"] == pytest.approx(1.0)
    w = joint_ap(recs, wrong, ["cup"], 0, rng)
    # right boxes and classes, wrong origins: in each origin the false positive ranks first,
    # so precision is 1/2 at full recall (the zero-weight true positive still comes last)
    assert w["joint_AP"] == pytest.approx(0.5)
