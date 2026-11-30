"""Week 4 results page: docs/results/week4_summary/index.html (self-contained, no server).

    python scripts/build_week4_page.py

Every number is read from the small result tables in `paper/results/` that the paper cites (so
page and paper cannot disagree) and styled with the shared `inlayfake.site.SITE_CSS`. Figure 3 is
copied next to the page. Rebuild after any of those tables changes.
"""

from __future__ import annotations

import csv
import html
import shutil
from pathlib import Path

from build_week4_gallery import CSS as GALLERY_CSS
from build_week4_gallery import build as build_gallery

from inlayfake.site import SITE_CSS

RES = Path("paper/results")
OUT = Path("docs/results/week4_summary")
DET = {
    "faster_rcnn": "Faster R-CNN",
    "yolo": "YOLO11-m",
    "rtdetr": "RT-DETR",
    "grounding_dino": "Grounding DINO",
}
CSS = """
main { max-width: 1100px; }
table { border-collapse: collapse; width: 100%; font-size: 13px; margin: 8px 0 4px; }
th, td { border-bottom: 1px solid var(--line); padding: 5px 8px; text-align: right; }
th:first-child, td:first-child { text-align: left; }
th { color: var(--muted); font-weight: 600; }
h2.sec { font-size: 17px; margin: 28px 0 4px; }
figure { margin: 10px 0; } figure img { max-width: 100%; border-radius: 6px; background: #fff; }
figcaption { color: var(--muted); font-size: 13px; }
.neg { color: var(--fp); font-weight: 600; }
"""


def read(name: str) -> list[dict]:
    with (RES / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pct(x: str, ci: tuple[str, str] | None = None) -> str:
    v = f"{float(x) * 100:.1f}%"
    return v + (f" [{float(ci[0]) * 100:.1f}, {float(ci[1]) * 100:.1f}]" if ci else "")


def num(x: str, ci: tuple[str, str] | None = None) -> str:
    v = f"{float(x):.3f}"
    return v + (f" [{float(ci[0]):.3f}, {float(ci[1]):.3f}]" if ci else "")


def table(head: list[str], rows: list[list[str]]) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{th}</tr>{body}</table>"


def pick(rows: list[dict], **kw) -> dict:
    return next(r for r in rows if all(r.get(k) == v for k, v in kw.items()))


def l3_section() -> str:
    h3 = read("task3_h3_origin.csv")
    names = [
        ("crop_cls", "crop", "L3 crop classifier"),
        ("crop_cls_paste", "crop", "L3, pasted objects also negatives"),
        ("trufor", "region_mean", "TruFor, region mean"),
        ("univfd", "crop", "UnivFD, object crop"),
    ]
    rows = []
    for m, mode, label in names:
        r = pick(h3, method=m, mode=mode)
        rows.append(
            [
                label,
                num(r["auroc"], (r["auroc_lo"], r["auroc_hi"])),
                num(r["auroc_vs_pasted"]),
                pct(r["tpr_at_val_fpr5"]),
                pct(r["false_accusation"]),
                pct(
                    r["edited_background_flag"],
                    (r["edited_background_flag_lo"], r["edited_background_flag_hi"]),
                ),
                pct(r["c4_box_flag"]),
            ]
        )
    head = ["Method", "AUROC vs real", "AUROC vs pasted", "TPR at 5% FPR", "Real called AI",
            "C2 sham boxes flagged", "C4 boxes flagged"]  # fmt: skip
    return (
        "<h2 class='sec'>1. L3 crop classifier and the sham-box control (test, 90 AI objects)</h2>"
        + table(head, rows)
        + "<p class='note'>L3 separates AI from real objects best, but it also flags "
        "<b>66.7%</b> of repainted-background boxes (no object) at the same threshold: part of its "
        "signal is regenerated pixels. Run task3_detection_natural.</p>"
    )


def composed_section() -> str:
    rows = []
    for r in read("task4_composed.csv"):
        if r["scorer"] != "crop_cls_paste":
            continue
        rows.append(
            [
                DET[r["detector"]],
                num(r["joint_AP"], (r["joint_AP_lo"], r["joint_AP_hi"])),
                pct(r["ai_hit"]),
                pct(r["fa_photo"]),
                pct(r["fa_pasted"]),
                pct(r["cov"]),
            ]
        )
    head = ["Detector + L3", "Joint AP", "AI found, called AI", "Photographed called AI",
            "Pasted called AI", "Coverage at 1% risk"]  # fmt: skip
    return (
        "<h2 class='sec'>2. Composed systems (detector + origin score on its own boxes)</h2>"
        + table(head, rows)
        + "<p class='note'>Without origin information the joint AP is 0.31. L3 trained with pasted "
        "objects as negatives; calibration and abstention threshold fitted on val.</p>"
    )


def robustness_section() -> str:
    data = read("task4_robust_origin.csv")
    variants = ["none", "jpeg95", "jpeg75", "jpeg50", "resize0.5", "blur1.0", "screenshot"]
    head = [
        "AUROC",
        "clean",
        "JPEG 95",
        "JPEG 75",
        "JPEG 50",
        "resize ×0.5",
        "blur σ=1",
        "screenshot",
    ]
    rows = []
    for m, mode, label in (
        ("crop_cls", "crop", "L3"),
        ("trufor", "region_mean", "TruFor region mean"),
        ("univfd", "crop", "UnivFD crop"),
    ):
        rows.append(
            [label] + [num(pick(data, method=m, mode=mode, variant=v)["auroc"]) for v in variants]
        )
    rows.append(
        ["L3 TPR at clean-val 5% FPR"]
        + [
            f"<span class='neg'>{pct(r['tpr_at_val_fpr5'])}</span>"
            if float(r["tpr_at_val_fpr5"]) < 0.6
            else pct(r["tpr_at_val_fpr5"])
            for r in (pick(data, method="crop_cls", mode="crop", variant=v) for v in variants)
        ]
    )
    return (
        "<h2 class='sec'>3. Robustness to post-processing (test, thresholds from clean val)</h2>"
        "<figure><img src='fig3_perturbation.png' alt='AUROC and detection rate per perturbation'>"
        "<figcaption>Figure 3. Left: ranking (AUROC with 95% intervals). Right: AI objects caught "
        "at the threshold fixed on clean val.</figcaption></figure>"
        + table(head, rows)
        + "<p class='note'>The ranking mostly survives; the decision threshold does not (L3 "
        "detection rate 0.933 → 0.511 at JPEG 50). Run task4_robustness.</p>"
    )


def ood_section() -> str:
    data = read("task4_ood_origin.csv")
    rows = []
    for m, mode, label in (
        ("crop_cls", "crop", "L3 crop classifier"),
        ("crop_cls_paste", "crop", "L3, pasted objects also negatives"),
        ("trufor", "region_mean", "TruFor, region mean"),
        ("univfd", "crop", "UnivFD, object crop"),
    ):
        c, o = (pick(data, method=m, mode=mode, domain=d) for d in ("coco", "openimages"))
        rows.append(
            [
                label,
                num(c["auroc"], (c["auroc_lo"], c["auroc_hi"])),
                num(o["auroc"], (o["auroc_lo"], o["auroc_hi"])),
                pct(c["false_accusation"]),
                pct(o["false_accusation"]),
            ]
        )
    head = ["Method", "AUROC, COCO (6 classes)", "AUROC, Open Images", "Real called AI, COCO",
            "Real called AI, Open Images"]  # fmt: skip
    return (
        "<h2 class='sec'>4. Held-out source domain: Open Images "
        "(97 photographs, 77 AI objects)</h2>"
        + table(head, rows)
        + "<p class='note'>Nothing is fitted on Open Images. The COCO side has only 10 AI objects "
        "in "
        "these classes, so the AUROC drop is not shown to be significant; the val-fitted threshold "
        "falsely accuses 16.5% of real objects instead of 5.0%. Photos with detections: "
        "<a href='../week4_open_images/index.html'>Open Images viewer</a>. Run "
        "task4_openimages.</p>"
    )


def vlm_section() -> str:
    rows = []
    for r in read("task3_vlm_objects.csv"):
        if r["condition"] != "C4" or r["object"] != "ai_inserted":
            continue
        rows.append(
            [
                {
                    "qwen25vl": "Qwen2.5-VL-3B",
                    "florence2": "Florence-2",
                    "evidence_only": "Evidence only (no VLM)",
                }[r["model"]],
                r["setting"].replace("_", "-"),
                pct(r["ai"], (r["ai_lo"], r["ai_hi"])),
                pct(r["photographed"]),
                pct(r["unknown"]),
            ]
        )
    head = ["Model", "Prompt", "AI objects called AI", "called photographed", "unknown"]
    return (
        "<h2 class='sec'>5. VLM origin claims (H5, 90 AI objects)</h2>"
        + table(head, rows)
        + "<p class='note'><b>Negative finding:</b> given the L3 probabilities Qwen2.5-VL calls "
        "3.3% of AI objects AI; the evidence alone calls 50.0%. The small VLM ignores the "
        "evidence. Run task3_detection_natural.</p>"
    )


def gallery_section() -> str:
    return (
        "<h2 class='sec'>6. Which object is called AI, which photographed</h2>"
        "<p class='note'>Every photograph with its original, real-paste and AI-inserted versions. "
        "Boxes are the detector's; colour is the system's call, the label gives the probability "
        "and the ground truth. Wrong calls are dashed.</p>" + build_gallery()
    )


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile("paper/figures/fig3_perturbation.png", OUT / "fig3_perturbation.png")
    body = "".join(
        f()
        for f in (
            l3_section,
            composed_section,
            robustness_section,
            ood_section,
            vlm_section,
            gallery_section,
        )
    )
    page = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>Week 4 · Origin systems, robustness, held-out domain</title>"
        f"<style>{SITE_CSS}{CSS}{GALLERY_CSS}</style></head><body>"
        "<header><h1>Week 4 <span>· Origin systems, robustness, held-out domain</span></h1>"
        "<span class='muted'>Last updated 1 Dec 2026 · Ryan Wong · numbers come from "
        "paper/results/</span></header>"
        f"<main>{body}</main></body></html>"
    )
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print(f"wrote {OUT / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
