"""Figure 3 (H4, post-processing): per-object origin AUROC and detection rate after re-encoding.

    python scripts/figure_perturbation.py

Reads `paper/results/task4_robust_origin.csv` (run task4_robustness, `evaluate_robustness.py`) and
writes `paper/figures/fig3_perturbation.{png,pdf}`. Left: AUROC of AI vs real objects with the 95%
bootstrap interval; right: the share of AI objects caught at the threshold that gave 5% false
positives on the *clean val* split (the threshold is not refitted per perturbation).
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VARIANTS = ["none", "jpeg95", "jpeg75", "jpeg50", "resize0.5", "blur1.0", "screenshot"]
LABELS = ["clean", "JPEG 95", "JPEG 75", "JPEG 50", "resize ×0.5", "blur σ=1", "screenshot"]
# (method, mode) -> style; palette as in fig2 (colour-blind safe, fixed order)
SERIES = [
    (("crop_cls", "crop"), "L3 crop classifier", "#2a78d6", "o", "-"),
    (("crop_cls_paste", "crop"), "L3, pastes as negatives", "#1b4f99", "D", "--"),
    (("trufor", "region_mean"), "TruFor, region mean", "#eb6834", "s", "-"),
    (("univfd", "crop"), "UnivFD, crop", "#1baf7a", "^", "-"),
]
SRC = Path("paper/results/task4_robust_origin.csv")


def load() -> dict:
    out: dict = {}
    for r in csv.DictReader(SRC.open(encoding="utf-8")):
        out[(r["method"], r["mode"], r["variant"])] = r
    return out


def main() -> int:
    data = load()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    x = list(range(len(VARIANTS)))
    for key, label, color, marker, ls in SERIES:
        rows = [data[(*key, v)] for v in VARIANTS]
        auc = [float(r["auroc"]) for r in rows]
        lo = [float(r["auroc_lo"]) for r in rows]
        hi = [float(r["auroc_hi"]) for r in rows]
        axes[0].plot(x, auc, color=color, marker=marker, ls=ls, label=label, lw=1.8, ms=5)
        axes[0].fill_between(x, lo, hi, color=color, alpha=0.12, lw=0)
        axes[1].plot(
            x,
            [float(r["tpr_at_val_fpr5"]) for r in rows],
            color=color,
            marker=marker,
            ls=ls,
            label=label,
            lw=1.8,
            ms=5,
        )
    axes[0].axhline(0.5, color="#8a8985", lw=1, ls=":")
    axes[0].set_ylabel("AUROC, AI vs real objects")
    axes[0].set_ylim(0.4, 1.0)
    axes[1].set_ylabel("AI objects caught at the clean-val 5% FPR threshold")
    axes[1].set_ylim(0.0, 1.0)
    for ax, title in zip(
        axes, ("Ranking (AUROC)", "Fixed threshold (detection rate)"), strict=True
    ):
        ax.set_xticks(x, LABELS, rotation=30, ha="right")
        ax.set_title(title, fontsize=11, loc="left")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    out = Path("paper/figures")
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig3_perturbation.{ext}", dpi=200)
    print(f"wrote {out / 'fig3_perturbation.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
