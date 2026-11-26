"""Calibration and selective prediction (ARCHITECTURE §3.11 `calibration.py`).

``p`` is a predicted probability of the positive class (AI origin), ``y`` the 0/1 truth.
"""

from __future__ import annotations

import numpy as np


def ece(p, y, bins: int = 15) -> float:
    """Expected calibration error of the positive-class probability (equal-width bins)."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    if not p.size:
        return float("nan")
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.sum() * abs(p[m].mean() - y[m].mean())
    return float(total / p.size)


def brier(p, y) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2)) if p.size else float("nan")


def risk_coverage(conf, err) -> tuple[np.ndarray, np.ndarray]:
    """Selective risk at every coverage: keep the most confident k predictions, k = 1..n.
    ``err`` is 1 where the decision is wrong. Returns (coverage, risk), both length n."""
    conf, err = np.asarray(conf, float), np.asarray(err, float)
    order = np.argsort(-conf, kind="stable")
    k = np.arange(1, conf.size + 1)
    return k / max(conf.size, 1), np.cumsum(err[order]) / k


def aurc(conf, err) -> float:
    """Area under the risk–coverage curve (lower is better); NaN without predictions."""
    if not np.size(conf):
        return float("nan")
    return float(np.mean(risk_coverage(conf, err)[1]))


def conf_for_risk(conf, err, target: float) -> float:
    """Smallest confidence threshold whose kept predictions (confidence >= threshold) have risk
    <= target, so coverage is the largest possible. ``inf`` if no threshold reaches the target."""
    conf, err = np.asarray(conf, float), np.asarray(err, float)
    if not conf.size:
        return float("inf")
    order = np.argsort(-conf, kind="stable")
    c, e = conf[order], err[order]
    risk = np.cumsum(e) / np.arange(1, c.size + 1)
    ok = np.flatnonzero((risk <= target) & np.r_[c[1:] != c[:-1], True])  # only at tie boundaries
    return float(c[ok.max()]) if ok.size else float("inf")


def platt_fit(logit, y) -> tuple[float, float]:
    """Logistic calibration p = sigmoid(a * logit + b), fitted on the given data."""
    from sklearn.linear_model import LogisticRegression

    x = np.asarray(logit, float).reshape(-1, 1)
    clf = LogisticRegression(C=1e6, max_iter=1000).fit(x, np.asarray(y, int))
    return float(clf.coef_[0, 0]), float(clf.intercept_[0])


def platt_apply(logit, a: float, b: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(a * np.asarray(logit, float) + b)))
