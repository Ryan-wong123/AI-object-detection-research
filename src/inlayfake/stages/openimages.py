"""Stage `openimages` (ARCHITECTURE §3.1b): the held-out source domain of H4.

    python -m inlayfake openimages --config configs/task4_openimages.yaml            # build
    python -m inlayfake openimages --config configs/task4_openimages.yaml --download # fetch files

Two steps, both resumable:

``--download`` (needs the network; the files are listed in ``data/openimages.py``) fetches the four
annotation CSVs of the ``ood.split`` split, picks the photographs (class-balanced, seeded), then
fetches only those photographs and the mask PNGs they need.

Without ``--download`` the stage builds ``<ood.root>/coco_format/instances.json`` and
``<ood.root>/images/`` from what is on disk (see the module docstring of ``data/openimages.py`` for
the label rules). Then the ordinary stages run on that file: ``sample`` (all test split),
``plan``, ``insert``, ``detect``, ``forensics`` ... with ``configs/task4_openimages.yaml``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from inlayfake.data import openimages as oi
from inlayfake.runlog import write_run_info
from inlayfake.stages.common import write_text_atomic

QUALIFY_EXCLUDE = {"person"}  # people are labelled, never an insertion target


def _paths(cfg: dict) -> tuple[Path, str, dict]:
    ood = cfg["ood"]
    return Path(ood["root"]), ood.get("split", "validation"), ood["class_map"]


def _tables(root: Path, split: str, class_map: dict):
    desc = oi.read_class_descriptions(root / "class-descriptions-boxable.csv")
    mids = oi.class_mids(desc, class_map)
    seg = oi.group_by_image(
        oi.read_csv(root / f"{split}-annotations-object-segmentation.csv"), mids
    )
    return mids, seg


def candidates(seg: dict, mids: dict) -> dict[str, set[str]]:
    """{image id: qualifying COCO classes with at least one mask row}."""
    out = {}
    for iid, rows in seg.items():
        cs = {mids[r["LabelName"]][1] for r in rows} - QUALIFY_EXCLUDE
        if cs:
            out[iid] = cs
    return out


def pick(cfg: dict, seg: dict, mids: dict) -> list[str]:
    """Candidate photographs in selection order (about 1.6 x n_sources, to allow for skips)."""
    ood = cfg["ood"]
    classes = sorted({c for _, c in mids.values()} - QUALIFY_EXCLUDE)
    rng = np.random.default_rng(cfg["seed"] + 7)
    n = int(round(ood["n_sources"] * ood.get("candidate_factor", 1.6)))
    return oi.stratified_pick(candidates(seg, mids), n, classes, rng)


def download(cfg: dict) -> dict:
    root, split, class_map = _paths(cfg)
    root.mkdir(parents=True, exist_ok=True)
    oi.download_annotations(root, split)
    mids, seg = _tables(root, split, class_map)
    ids = pick(cfg, seg, mids)
    got = oi.download_images(root, split, ids)
    mask_paths = [r["MaskPath"] for i in ids for r in seg[i] if got.get(i)]
    oi.download_masks(root, split, mask_paths)
    return {
        "candidates": len(ids),
        "images_downloaded": sum(got.values()),
        "masks": len(mask_paths),
    }


def build(cfg: dict) -> dict:
    root, split, class_map = _paths(cfg)
    ood = cfg["ood"]
    mids, seg = _tables(root, split, class_map)
    boxes = oi.group_by_image(oi.read_csv(root / f"{split}-annotations-bbox.csv"), mids)
    order = [i for i in pick(cfg, seg, mids) if (root / "downloads" / f"{i}.jpg").exists()]
    labels = oi.image_level(
        oi.read_csv(root / f"{split}-annotations-human-imagelabels-boxable.csv"), set(order)
    )
    coco = json.loads(Path(ood["coco_annotations"]).read_text(encoding="utf-8"))
    coco_ids = {c["name"]: c["id"] for c in coco["categories"]}
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    min_side = cfg["sampling"].get("min_image_side", 256)
    min_iou = float(ood.get("min_mask_box_iou", 0.7))

    def loader(mask_path: str):
        p = root / "masks" / mask_path
        return np.asarray(Image.open(p).convert("L")) if p.exists() else None

    images, anns, id_map, skipped = [], [], {}, {}
    aid, k = oi.ID_OFFSET, 0
    for iid in order:
        if len(images) >= int(ood["n_sources"]):
            break
        src = root / "downloads" / f"{iid}.jpg"
        with Image.open(src) as im:
            width, height = im.size
            orient = im.getexif().get(0x0112)
        if orient not in (None, 1):
            skipped[iid] = "exif rotation"
            continue
        if min(width, height) < min_side:
            skipped[iid] = "too small"
            continue
        k += 1
        entry, a, aid_next = oi.build_image(
            iid, k, (width, height), seg[iid], boxes.get(iid, []), labels.get(iid, {}),
            mids, coco_ids, loader, min_iou, aid + 1,
        )  # fmt: skip
        if not any(x["iscrowd"] == 0 and x["category_id"] != coco_ids["person"] for x in a):
            k -= 1
            skipped[iid] = "no usable mask"
            continue
        dest = img_dir / entry["file_name"]
        if not dest.exists():
            shutil.copyfile(src, dest)  # the original bytes: C0 is untouched
        images.append(entry)
        anns += a
        aid = aid_next
        id_map[entry["id"]] = iid
    out = {
        "images": images,
        "annotations": anns,
        "categories": coco["categories"],
        "info": {"description": "Open Images validation subset, COCO format (inlayfake adapter)"},
    }
    ann_path = Path(cfg["paths"]["coco_annotations"])
    write_text_atomic(ann_path, json.dumps(out))
    write_text_atomic(ann_path.with_name("id_map.json"), json.dumps(id_map, indent=1))
    crowd = sum(a["iscrowd"] for a in anns)
    return {
        "images": len(images),
        "instances": len(anns) - crowd,
        "ignore_boxes": crowd,
        "skipped": skipped,
        "annotation_file": ann_path.as_posix(),
    }


def run(cfg: dict, download_files: bool = False, **_) -> dict:
    res = download(cfg) if download_files else build(cfg)
    write_run_info(Path(cfg["ood"]["root"]), "openimages", cfg, res)
    return res
