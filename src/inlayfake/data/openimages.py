"""Open Images V7 adapter: the held-out source domain of H4 (PRD §3, ARCHITECTURE §3.1b).

The adapter turns about 100 Open Images validation photographs into a **COCO-format** annotation
file plus an image folder, so that every existing stage (`sample`, `plan`, `insert`, `detect`,
`forensics`, ...) runs on them unchanged through ``paths.coco_annotations`` / ``paths.coco_images``.
Nothing here is fitted: classifiers, calibrators and thresholds still come from COCO.

What is kept and how Open Images labels become COCO-style labels:

* ``ood.class_map`` maps Open Images display names to COCO category names. Only mapped classes are
  annotated; Person is mapped so that people are labelled (never an insertion target).
* A box with a segmentation mask becomes a normal instance (mask stored as RLE). The mask must agree
  with its box (IoU >= ``min_mask_box_iou`` after placing it on the image), else the box is treated
  as unmasked.
* A box without a usable mask, and every ``IsGroupOf`` box, becomes an ignore region (COCO crowd
  box): the object exists but has no instance label.
* Open Images boxes are exhaustive only for classes verified at image level. A mapped class with no
  image-level verdict (neither verified present nor verified absent) is **unverified** for that
  photo: its name goes into the image's ``unverified`` list and ``add_unverified_regions`` turns it
  into a whole-image ignore region when the ledger is loaded, so detections of that class are not
  scored as false positives (PRD §Risks).
* Photographs with an EXIF rotation, a short side below ``sampling.min_image_side`` or no usable
  mask are skipped. Selection is class-balanced round robin over the insertable classes with a
  seeded generator, so it is reproducible.

Image ids in the converted file are ``ID_OFFSET + k`` (k = 1, 2, ... in selection order) and
annotation ids count up from ``ID_OFFSET``, so they never collide with COCO ids; ``id_map.json``
maps back.
"""

from __future__ import annotations

import csv
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ID_OFFSET = 10_000_000
BASE = "https://storage.googleapis.com/openimages/v5"
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"
ANNOTATION_FILES = {  # local name -> URL (public bucket; sizes checked 2026-11-30)
    "class-descriptions-boxable.csv": f"{BASE}/class-descriptions-boxable.csv",  # 12 KB
    "{split}-annotations-object-segmentation.csv": (
        f"{BASE}/{{split}}-annotations-object-segmentation.csv"  # 2.9 MB (validation)
    ),
    "{split}-annotations-bbox.csv": f"{BASE}/{{split}}-annotations-bbox.csv",  # 25 MB (validation)
    "{split}-annotations-human-imagelabels-boxable.csv": (
        f"{BASE}/{{split}}-annotations-human-imagelabels-boxable.csv"  # 10.6 MB (validation)
    ),
}
MASK_ZIP_URL = f"{BASE}/{{split}}-masks/{{split}}-masks-{{prefix}}.zip"  # 3.7 MB each, 16 prefixes


# ---------------------------------------------------------------- tables


def read_csv(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_class_descriptions(path: str | Path) -> list[dict]:
    """The class list has no header row: ``MID,DisplayName``."""
    with Path(path).open(encoding="utf-8", newline="") as f:
        return [{"LabelName": r[0], "DisplayName": r[1]} for r in csv.reader(f) if len(r) >= 2]


def class_mids(desc_rows: list[dict], class_map: dict[str, str]) -> dict[str, tuple[str, str]]:
    """{MID: (open images name, COCO name)} for the mapped classes; a missing name is an error."""
    by_name = {r["DisplayName"]: r["LabelName"] for r in desc_rows}
    missing = [n for n in class_map if n not in by_name]
    if missing:
        raise ValueError(f"Open Images classes not found in class-descriptions: {missing}")
    return {by_name[n]: (n, coco) for n, coco in class_map.items()}


def group_by_image(rows: list[dict], mids: dict) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["LabelName"] in mids:
            out[r["ImageID"]].append(r)
    return dict(out)


def image_level(rows: list[dict], wanted: set[str]) -> dict[str, dict[str, int]]:
    """{ImageID: {MID: confidence}} for the wanted images (1 = verified present, 0 = absent)."""
    out: dict[str, dict[str, int]] = defaultdict(dict)
    for r in rows:
        if r["ImageID"] in wanted and "verification" in r.get("Source", ""):
            out[r["ImageID"]][r["LabelName"]] = int(float(r["Confidence"]))
    return dict(out)


def stratified_pick(
    candidates: dict[str, set[str]], n: int, classes: list[str], rng: np.random.Generator
) -> list[str]:
    """Round robin over ``classes``: each turn takes the next unused photo that contains the class.
    ``candidates``: {image id: set of COCO class names among the qualifying classes}."""
    pools = {}
    for c in classes:
        ids = sorted(i for i, cs in candidates.items() if c in cs)
        pools[c] = [ids[k] for k in rng.permutation(len(ids))]
    chosen: list[str] = []
    seen: set[str] = set()
    while len(chosen) < n and any(pools.values()):
        for c in classes:
            while pools[c] and pools[c][0] in seen:
                pools[c].pop(0)
            if pools[c] and len(chosen) < n:
                chosen.append(pools[c].pop(0))
                seen.add(chosen[-1])
    return chosen


# ---------------------------------------------------------------- masks and geometry


def place_mask(png: np.ndarray, width: int, height: int, box: list[float]) -> np.ndarray:
    """Boolean HxW mask on the image. The PNG is used as it is if it has the image size; if it has
    the size of the box (+-2 px) it is the mask of the box area; otherwise it is stretched to the
    image (nearest neighbour). ``box`` = [x, y, w, h] in pixels."""
    m = png > 127
    if m.shape == (height, width):
        return m
    x, y, w, h = box
    x0, y0 = int(round(x)), int(round(y))
    bw, bh = int(round(w)), int(round(h))
    if abs(m.shape[1] - bw) <= 2 and abs(m.shape[0] - bh) <= 2 and bw > 0 and bh > 0:
        crop = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((bw, bh), Image.NEAREST))
        full = np.zeros((height, width), dtype=bool)
        xe, ye = min(x0 + bw, width), min(y0 + bh, height)
        full[y0:ye, x0:xe] = crop[: ye - y0, : xe - x0] > 127
        return full
    stretched = Image.fromarray(m.astype(np.uint8) * 255).resize((width, height), Image.NEAREST)
    return np.asarray(stretched) > 127


def mask_bbox(mask: np.ndarray) -> list[float] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [
        float(xs.min()),
        float(ys.min()),
        float(xs.max() - xs.min() + 1),
        float(ys.max() - ys.min() + 1),
    ]


def box_iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def rle(mask: np.ndarray) -> dict:
    from pycocotools import mask as mask_utils

    r = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": r["counts"].decode("ascii")}


def pixel_box(row: dict, width: int, height: int) -> list[float]:
    x0, x1 = float(row["BoxXMin"]) * width, float(row["BoxXMax"]) * width
    y0, y1 = float(row["BoxYMin"]) * height, float(row["BoxYMax"]) * height
    return [x0, y0, x1 - x0, y1 - y0]


def bbox_pixel_box(row: dict, width: int, height: int) -> list[float]:
    x0, x1 = float(row["XMin"]) * width, float(row["XMax"]) * width
    y0, y1 = float(row["YMin"]) * height, float(row["YMax"]) * height
    return [x0, y0, x1 - x0, y1 - y0]


def box_polygon(box: list[float]) -> list[list[float]]:
    x, y, w, h = box
    return [[x, y, x + w, y, x + w, y + h, x, y + h]]


# ---------------------------------------------------------------- building the COCO-format file


def build_image(
    image_id: str,
    k: int,
    size: tuple[int, int],
    seg_rows: list[dict],
    box_rows: list[dict],
    levels: dict[str, int],
    mids: dict[str, tuple[str, str]],
    coco_ids: dict[str, int],
    mask_loader,
    min_iou: float,
    next_ann_id: int,
) -> tuple[dict, list[dict], int]:
    """(image entry, annotation list, next annotation id) for one photograph.

    ``mask_loader(mask_path) -> uint8 array or None``. ``size`` = (width, height)."""
    width, height = size
    anns: list[dict] = []
    masked_boxes: list[list[float]] = []
    aid = next_ann_id

    def add(cat: str, box: list[float], crowd: int, seg, area: float) -> None:
        nonlocal aid
        anns.append(
            {
                "id": aid,
                "image_id": ID_OFFSET + k,
                "category_id": coco_ids[cat],
                "bbox": [round(float(v), 2) for v in box],
                "area": float(area),
                "iscrowd": crowd,
                "segmentation": seg,
            }
        )
        aid += 1

    kept_masks: set[tuple[str, int]] = set()
    for r in seg_rows:
        _, cat = mids[r["LabelName"]]
        box = pixel_box(r, width, height)
        png = mask_loader(r["MaskPath"])
        if png is None:
            continue
        m = place_mask(png, width, height, box)
        tight = mask_bbox(m)
        if tight is None or box_iou(tight, box) < min_iou:
            continue
        add(cat, tight, 0, rle(m), int(m.sum()))
        masked_boxes.append(box)
        kept_masks.add((r["LabelName"], len(masked_boxes) - 1))
    for r in box_rows:  # boxes with no mask, and groups: ignore regions
        _, cat = mids[r["LabelName"]]
        box = bbox_pixel_box(r, width, height)
        is_group = str(r.get("IsGroupOf", "0")) == "1"
        if not is_group and any(box_iou(box, mb) >= 0.5 for mb in masked_boxes):
            continue
        add(cat, box, 1, box_polygon(box), box[2] * box[3])
    unverified = sorted({c for m, (_, c) in mids.items() if m not in levels})
    entry = {
        "id": ID_OFFSET + k,
        "file_name": f"{image_id}.jpg",
        "width": width,
        "height": height,
        "open_images_id": image_id,
        "unverified": unverified,
    }
    return entry, anns, aid


def add_unverified_regions(records: list, index) -> list:
    """Whole-image ignore region for each class the photo's Open Images labels leave unverified
    (see the module docstring). Records of other datasets are returned unchanged."""
    from dataclasses import replace

    out = []
    for r in records:
        if r.source_dataset == "coco":
            out.append(r)
            continue
        names = index.images.get(int(r.source_id), {}).get("unverified", [])
        if not names:
            out.append(r)
            continue
        box = [0.0, 0.0, float(r.width), float(r.height)]
        have = {(g["category"], tuple(g["bbox"])) for g in r.ignore_regions}
        add = [{"category": n, "bbox": box} for n in names if (n, tuple(box)) not in have]
        out.append(replace(r, ignore_regions=list(r.ignore_regions) + add))
    return out


# ---------------------------------------------------------------- download (explicit, opt-in)


def _fetch(url: str, dest: Path) -> bool:
    """Download ``url`` to ``dest`` (atomic, skipped if present). False if the server says 404."""
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as f:  # noqa: S310
            while chunk := resp.read(1 << 20):
                f.write(chunk)
    except urllib.error.HTTPError as e:
        tmp.unlink(missing_ok=True)
        if e.code == 404:
            return False
        raise
    tmp.replace(dest)
    return True


def download_annotations(root: Path, split: str) -> list[Path]:
    out = []
    for name, url in ANNOTATION_FILES.items():
        dest = root / name.format(split=split)
        _fetch(url.format(split=split), dest)
        out.append(dest)
    return out


def download_images(root: Path, split: str, ids: list[str]) -> dict[str, bool]:
    return {
        i: _fetch(IMAGE_URL.format(split=split, image_id=i), root / "downloads" / f"{i}.jpg")
        for i in ids
    }


def download_masks(root: Path, split: str, mask_paths: list[str]) -> list[Path]:
    """Fetch the mask zips for the needed prefixes and extract just the wanted PNGs."""
    wanted = defaultdict(list)
    for p in mask_paths:
        wanted[p[0]].append(p)
    out = []
    for prefix, names in sorted(wanted.items()):
        zpath = root / "masks_zip" / f"{split}-masks-{prefix}.zip"
        _fetch(MASK_ZIP_URL.format(split=split, prefix=prefix), zpath)
        with zipfile.ZipFile(zpath) as z:
            have = set(z.namelist())
            for n in names:
                dest = root / "masks" / n
                if n in have and not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(z.read(n))
                out.append(dest)
    return out
