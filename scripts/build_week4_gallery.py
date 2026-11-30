"""Image comparison for the week-4 page: which object is called AI, which photographed.

    python scripts/build_week4_gallery.py        # writes docs/results/week4_summary/gallery.html
                                                  # fragment + img/, used by build_week4_page.py

For every test photograph that has C1 (unedited), C3 (real object pasted) and C4 (AI-inserted
object) the page shows the three versions side by side. Every object the detector (Faster R-CNN,
score >= 0.5, at most 12 boxes, the same boxes the origin-aware VLM prompt used) found is boxed:
  colour   the composed system's call: red = AI, green = photographed (L3 crop classifier,
           calibrated on COCO val, p_AI >= 0.5; nothing is fitted on the shown photographs)
  label    p_AI, and the ground truth in the ledger (AI-inserted / pasted / real); a box whose
           call disagrees with the truth is dashed and marked "wrong"
  Qwen2.5-VL's call (COCO photographs only) is added when it was run with the evidence.
Two sections: the 90 COCO test photographs and the Open Images photographs with an AI edit.
Truth is evaluation metadata; it is never an input of any model (golden rule 3).
"""

from __future__ import annotations

import html
import json
from pathlib import Path

from PIL import Image

from inlayfake.config import load_config
from inlayfake.eval.calibration import platt_apply
from inlayfake.eval.composed import label_predictions
from inlayfake.stages.common import load_records, run_dir
from inlayfake.stages.compose import load_scores
from inlayfake.stages.detect import load_detections
from inlayfake.stages.vlm import grounding_boxes
from inlayfake.vlm.evidence import fit_platt

OUT = Path("docs/results/week4_summary")
SHOW = ("C1", "C3", "C4")
TITLES = {"C1": "C1 · original", "C3": "C3 · real object pasted", "C4": "C4 · AI-inserted object"}
MAX_SIDE = 480
CSS = """
details.gal { margin: 14px 0; } details.gal > summary { cursor: pointer; font-weight: 600; }
.leg { display: flex; flex-wrap: wrap; gap: 16px; color: var(--muted); font-size: 13px;
  margin: 8px 0; }
.leg i { display: inline-block; width: 16px; height: 10px; margin-right: 6px;
  border: 2px solid; }
.pg { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
.pg .cap { font-size: 12px; color: var(--muted); margin-bottom: 2px; }
.pg .w { position: relative; line-height: 0; }
.pg img { width: 100%; height: 100%; display: block; border-radius: 4px; }
.pg svg { position: absolute; inset: 0; width: 100%; height: 100%; }
@media (max-width: 700px) { .pg { grid-template-columns: 1fr; } }
"""
AI_COLOR, REAL_COLOR = "#e03a2f", "#1f9d55"


def truth_of(box: dict) -> str:
    if "origin" not in box:
        return "unlabelled"
    return {"ai_inserted": "AI-inserted", "real_pasted": "pasted"}.get(box["origin"], "real")


def box_svg(rec, boxes: list[dict]) -> str:
    W, H = rec.width, rec.height
    fs = max(H, W) * 0.024
    parts = [f"<svg viewBox='0 0 {W} {H}' preserveAspectRatio='none'>"]
    for b in boxes:
        x, y, w, h = b["bbox"]
        ai = b["p_ai"] >= 0.5
        color = AI_COLOR if ai else REAL_COLOR
        wrong = "y" in b and (b["y"] == 1) != ai
        truth = truth_of(b)
        tag = f"{'AI' if ai else 'photo'} {b['p_ai'] * 100:.0f}%"
        if b.get("qwen"):
            tag += f" · Qwen {b['qwen']}"
        tag += f" · truth {truth}" + (" ✗" if wrong else "")
        dash = " stroke-dasharray='8 5'" if wrong else ""
        parts.append(
            f"<rect x='{x:.1f}' y='{y:.1f}' width='{w:.1f}' height='{h:.1f}' fill='none' "
            f"stroke='{color}' stroke-width='{3 if wrong else 2}' "
            f"vector-effect='non-scaling-stroke'{dash}>"
            f"<title>{html.escape(b['category'])}: {html.escape(tag)}</title></rect>"
        )
        # label only what matters: called AI, truly AI or pasted, or a wrong call; the other
        # boxes are plain real objects called photographed (hover a box for its details)
        if ai or wrong or truth in ("AI-inserted", "pasted"):
            ty = y - fs * 0.35 if y > fs * 1.4 else y + h + fs * 1.0
            tx = min(max(x + 3, 2), max(W - len(tag) * fs * 0.55, 2))
            parts.append(
                f"<text x='{tx:.1f}' y='{ty:.1f}' font-size='{fs:.1f}' fill='{color}' "
                "stroke='#fff' stroke-width='3' paint-order='stroke' font-family='sans-serif' "
                f"font-weight='600'>{html.escape(tag)}</text>"
            )
    return "".join(parts) + "</svg>"


def photo_card(source_id, recs: dict, boxes_by_cond: dict, img_dir: Path, href: str) -> str:
    panels = []
    for cond in SHOW:
        rec = recs[cond]
        dest = img_dir / f"{rec.image_id}.jpg"
        if not dest.exists():
            with Image.open(rec.path) as im:
                im = im.convert("RGB")
                im.thumbnail((MAX_SIDE, MAX_SIDE))
                im.save(dest, quality=72)
        panels.append(
            f"<div><div class='cap'>{TITLES[cond]}</div>"
            f"<div class='w' style='aspect-ratio:{rec.width}/{rec.height}'>"
            f"<img loading='lazy' src='{href}/{dest.name}' alt='{cond} {source_id}'>"
            f"{box_svg(rec, boxes_by_cond[cond])}</div></div>"
        )
    ai = [b for b in boxes_by_cond["C4"] if b.get("origin") == "ai_inserted"]
    found = (
        f"AI object found: called {'AI' if ai[0]['p_ai'] >= 0.5 else 'photographed'}"
        if ai
        else "AI object not found by the detector"
    )
    return (
        f"<div class='card'><h2>Photo {html.escape(str(source_id))} "
        f"<span>· {found}</span></h2><div class='pg'>{''.join(panels)}</div></div>"
    )


def coco_boxes(ccfg: dict) -> dict:
    """image id -> boxes with p_ai and Qwen's call, straight from the origin-aware VLM outputs."""
    vdir = run_dir(ccfg) / "vlm"
    ev = {}
    for line in (vdir / "evidence_only__origin_aware.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        ev[r["image_id"]] = r["boxes"]
    qw = {}
    path = vdir / "qwen25vl__origin_aware.jsonl"
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        qw[r["image_id"]] = {c["box_id"]: c["origin"] for c in r["claims"]}
    short = {"ai": "AI", "photographed": "photo", "unknown": "?"}
    out = {}
    for iid, boxes in ev.items():
        out[iid] = [b | {"qwen": short.get(qw.get(iid, {}).get(b["id"], ""), "")} for b in boxes]
    return out


def oi_boxes(cfg: dict, ccfg: dict, recs: list) -> dict:
    scorer = ccfg["vlm"]["evidence"]["scorer"]
    det = ccfg["vlm"]["evidence"]["detector"]
    weights, a, b = fit_platt(ccfg, det, scorer)
    dets = load_detections(cfg, det)
    scored = load_scores(run_dir(cfg), det, recs, cfg["compose"], dets, weights)
    g = ccfg["vlm"]["grounding"]
    out = {}
    for r in recs:
        boxes = grounding_boxes(dets.get(r.image_id, []), g["score"], g["max_boxes"])
        for box in boxes:  # same box -> the scored detection's logit
            m = next(
                d
                for d in scored[r.image_id]
                if d["category"] == box["category"]
                and all(abs(u - v) < 0.06 for u, v in zip(d["bbox"], box["bbox"], strict=True))
            )
            box["p_ai"] = float(platt_apply(m["z"], a, b))
        out[r.image_id] = boxes
    return out


def with_truth(rec, boxes: list[dict], iou_thr: float, min_score: float) -> list[dict]:
    truth = {json.dumps(d["bbox"]): d for d in label_predictions(rec, boxes, iou_thr, min_score)}
    return [truth.get(json.dumps(b["bbox"]), b) for b in boxes]


def section(title: str, note: str, cards: list[str], open_: bool) -> str:
    return (
        f"<details class='gal'{' open' if open_ else ''}><summary>{html.escape(title)} "
        f"<span class='muted'>({len(cards)} photographs)</span></summary>"
        f"<p class='note'>{note}</p>{''.join(cards)}</details>"
    )


def build() -> str:
    ccfg = load_config("configs/task4_vlm.yaml")
    ocfg = load_config("configs/task4_openimages.yaml")
    iou_thr, min_score = ccfg["eval"]["iou_threshold"], 0.5
    html_parts = [
        "<div class='leg'>"
        f"<span><i style='border-color:{AI_COLOR}'></i>called AI (p_AI ≥ 50%)</span>"
        f"<span><i style='border-color:{REAL_COLOR}'></i>called photographed</span>"
        "<span><i style='border-style:dashed;border-color:#888'></i>dashed = wrong call</span>"
        "<span>label: p_AI · [Qwen2.5-VL call] · ground truth</span></div>"
    ]
    for key, cfg_, title, note in (
        (
            "coco",
            ccfg,
            "COCO test photographs (benchmark)",
            "Calls come from the composed system (L3 crop classifier on the detector's boxes, "
            "calibrated on val). Qwen2.5-VL was given the same probabilities in its prompt. "
            "A red box on a C1 photograph is a false accusation of a real object.",
        ),
        (
            "oi",
            ocfg,
            "Open Images photographs (held-out domain)",
            "Same system, nothing refitted on these photographs. Only photographs with a verified "
            "AI edit are shown.",
        ),
    ):
        recs_all = [
            r
            for r in load_records(cfg_)
            if r.condition.value in SHOW and (key == "oi" or r.split == "test")
        ]
        by_src: dict = {}
        for r in recs_all:
            by_src.setdefault(r.source_id, {})[r.condition.value] = r
        by_src = {s: d for s, d in by_src.items() if set(SHOW) <= set(d)}
        flat = [r for d in by_src.values() for r in d.values()]
        boxes = coco_boxes(ccfg) if key == "coco" else oi_boxes(cfg_, ccfg, flat)
        img_dir = OUT / "img" / key
        img_dir.mkdir(parents=True, exist_ok=True)
        cards = []
        for sid in sorted(by_src, key=str):
            recs = by_src[sid]
            bc = {c: with_truth(recs[c], boxes[recs[c].image_id], iou_thr, min_score) for c in SHOW}
            cards.append(photo_card(sid, recs, bc, img_dir, f"img/{key}"))
        html_parts.append(section(title, note, cards, key == "coco"))
        print(f"[gallery] {key}: {len(cards)} photographs")
    return "".join(html_parts)


def main() -> int:
    (OUT).mkdir(parents=True, exist_ok=True)
    (OUT / "gallery_fragment.html").write_text(build(), encoding="utf-8")
    print(f"wrote {OUT / 'gallery_fragment.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
