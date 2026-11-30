"""Open Images adapter: tables, masks, the COCO-format conversion and the stages on top (CPU,
synthetic files; no network)."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from inlayfake.data import openimages as oi
from inlayfake.stages import generate, openimages, plan, sample
from inlayfake.stages.common import load_coco, load_records

MID = {"Chair": "/m/chair", "Dog": "/m/dog", "Person": "/m/person", "Mug": "/m/mug"}
CLASS_MAP = {"Chair": "chair", "Dog": "dog", "Person": "person", "Mug": "cup"}
W, H = 320, 240


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def seg_row(iid, label, i, box):
    x0, x1, y0, y1 = box
    return {
        "MaskPath": f"{iid}_{label[3:]}_{i}.png",
        "ImageID": iid,
        "LabelName": label,
        "BoxID": str(i),
        "BoxXMin": x0,
        "BoxXMax": x1,
        "BoxYMin": y0,
        "BoxYMax": y1,
        "PredictedIoU": "0.9",
        "Clicks": "0",
    }


def box_row(iid, label, box, group=0):
    x0, x1, y0, y1 = box
    return {
        "ImageID": iid,
        "Source": "xclick",
        "LabelName": label,
        "Confidence": "1",
        "XMin": x0,
        "XMax": x1,
        "YMin": y0,
        "YMax": y1,
        "IsGroupOf": group,
    }


@pytest.fixture
def oi_root(tmp_path):
    root = tmp_path / "openimages"
    (root / "downloads").mkdir(parents=True)
    (root / "masks").mkdir()
    with (root / "class-descriptions-boxable.csv").open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([(v, k) for k, v in MID.items()])  # the real file has no header
    segs, boxes, labels = [], [], []
    rng = np.random.default_rng(1)
    for iid in ["aaa", "bbb", "ccc", "ddd"]:
        arr = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
        Image.fromarray(arr).save(root / "downloads" / f"{iid}.jpg", quality=90)
        # a chair with a full-size mask, a dog with a box-size mask (alternating)
        chair = (0.1, 0.4, 0.2, 0.7)
        full = np.zeros((H, W), dtype=np.uint8)
        full[int(0.2 * H) : int(0.7 * H), int(0.1 * W) : int(0.4 * W)] = 255
        Image.fromarray(full).save(root / "masks" / f"{iid}_chair_0.png")
        segs.append(seg_row(iid, "/m/chair", 0, chair))
        boxes.append(box_row(iid, "/m/chair", chair))
        dog = (0.55, 0.9, 0.4, 0.9)
        bw, bh = int(0.35 * W), int(0.5 * H)
        Image.fromarray(np.full((bh, bw), 255, np.uint8)).save(root / "masks" / f"{iid}_dog_1.png")
        segs.append(seg_row(iid, "/m/dog", 1, dog))
        boxes.append(box_row(iid, "/m/dog", dog))
        labels += [
            {"ImageID": iid, "Source": "verification", "LabelName": "/m/chair", "Confidence": "1"},
            {"ImageID": iid, "Source": "verification", "LabelName": "/m/dog", "Confidence": "1"},
        ]
        if iid == "aaa":  # an unmasked mug box, a group of chairs; person not verified
            boxes.append(box_row(iid, "/m/mug", (0.6, 0.7, 0.05, 0.15)))
            boxes.append(box_row(iid, "/m/chair", (0.45, 0.55, 0.6, 0.8), group=1))
    write_csv(root / "validation-annotations-object-segmentation.csv", segs)
    write_csv(root / "validation-annotations-bbox.csv", boxes)
    write_csv(root / "validation-annotations-human-imagelabels-boxable.csv", labels)
    return root


@pytest.fixture
def oi_cfg(cfg, oi_root, tmp_path):
    from inlayfake.config import deep_merge

    coco = Path(cfg["paths"]["coco_annotations"])
    out = deep_merge(
        cfg,
        {
            "seed": 5,
            "source_dataset": "openimages",
            "ood": {
                "root": str(oi_root),
                "split": "validation",
                "n_sources": 3,
                "candidate_factor": 1.6,
                "min_mask_box_iou": 0.7,
                "class_map": CLASS_MAP,
                "coco_annotations": str(coco),
            },
            "sampling": {
                "split": {"train": 0.0, "val": 0.0, "test": 1.0},
                "n_sources": 10,
                "min_image_side": 200,
            },
            "placement": {"class_choice": "in_photo", "audit_decisions": None},
            "paths": {
                "coco_annotations": str(oi_root / "coco_format" / "instances.json"),
                "coco_images": str(oi_root / "images"),
                "work": str(tmp_path / "work_oi"),
            },
        },
    )
    out["ood"]["class_map"] = dict(CLASS_MAP)  # the merge would keep the default map's classes
    return out


def test_place_mask_formats():
    full = np.zeros((240, 320), np.uint8)
    full[50:100, 30:90] = 255
    m = oi.place_mask(full, 320, 240, [30, 50, 60, 50])
    assert m.shape == (240, 320) and m.sum() == 50 * 60
    crop = np.full((50, 60), 255, np.uint8)  # the mask of the box area only
    m2 = oi.place_mask(crop, 320, 240, [30, 50, 60, 50])
    assert m2[50:100, 30:90].all() and m2.sum() == 50 * 60
    odd = np.full((120, 160), 255, np.uint8)  # another size: stretched over the image
    assert oi.place_mask(odd, 320, 240, [0, 0, 10, 10]).all()
    assert oi.mask_bbox(m) == [30.0, 50.0, 60.0, 50.0]
    assert oi.box_iou([0, 0, 10, 10], [5, 0, 10, 10]) == pytest.approx(50 / 150)


def test_class_mids_and_image_level():
    rows = [{"LabelName": "/m/a", "DisplayName": "Chair"}]
    assert oi.class_mids(rows, {"Chair": "chair"}) == {"/m/a": ("Chair", "chair")}
    with pytest.raises(ValueError):
        oi.class_mids(rows, {"Dog": "dog"})
    lab = oi.image_level(
        [
            {"ImageID": "x", "Source": "verification", "LabelName": "/m/a", "Confidence": "1"},
            {"ImageID": "x", "Source": "verification", "LabelName": "/m/b", "Confidence": "0"},
            {"ImageID": "y", "Source": "verification", "LabelName": "/m/a", "Confidence": "1"},
        ],
        {"x"},
    )
    assert lab == {"x": {"/m/a": 1, "/m/b": 0}}


def test_stratified_pick_is_balanced_and_deterministic():
    cands = {f"i{k}": {"chair"} for k in range(10)} | {f"j{k}": {"dog"} for k in range(2)}
    a = oi.stratified_pick(cands, 4, ["chair", "dog"], np.random.default_rng(0))
    b = oi.stratified_pick(cands, 4, ["chair", "dog"], np.random.default_rng(0))
    assert a == b and len(a) == 4
    assert sum(i.startswith("j") for i in a) == 2  # round robin: the rare class is not drowned


def test_build_converts_labels(oi_cfg, oi_root):
    res = openimages.run(oi_cfg)
    assert res["images"] == 3 and not res["skipped"]
    data = json.loads((oi_root / "coco_format" / "instances.json").read_text())
    ids = {i["id"] for i in data["images"]}
    assert min(ids) > oi.ID_OFFSET and len(ids) == 3
    cat = {c["id"]: c["name"] for c in data["categories"]}
    by_img = {}
    for a in data["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    for im in data["images"]:
        anns = by_img[im["id"]]
        inst = [(cat[a["category_id"]], a["bbox"]) for a in anns if not a["iscrowd"]]
        assert sorted(c for c, _ in inst) == ["chair", "dog"]  # both masks agree with their boxes
        chair = next(b for c, b in inst if c == "chair")
        assert chair == pytest.approx([32, 48, 96, 120], abs=1.5)
        dog = next(b for c, b in inst if c == "dog")
        assert dog == pytest.approx([176, 96, 112, 120], abs=2.5)
        assert im["unverified"] == ["cup", "person"]  # no image-level verdict for these
        if im["open_images_id"] == "aaa":
            crowd = [a for a in anns if a["iscrowd"]]
            assert sorted(cat[a["category_id"]] for a in crowd) == ["chair", "cup"]
    idx = load_coco(oi_cfg)
    a0 = next(a for a in data["annotations"] if not a["iscrowd"])
    assert idx.ann_mask(a0).sum() == a0["area"]  # RLE round trip
    assert (oi_root / "images" / "aaa.jpg").read_bytes() == (
        oi_root / "downloads" / "aaa.jpg"
    ).read_bytes()
    assert json.loads((oi_root / "coco_format" / "id_map.json").read_text())


def test_skips_rotated_and_small(oi_cfg, oi_root):
    im = Image.open(oi_root / "downloads" / "bbb.jpg")
    exif = im.getexif()
    exif[0x0112] = 6
    im.save(oi_root / "downloads" / "bbb.jpg", exif=exif)
    Image.new("RGB", (100, 80)).save(oi_root / "downloads" / "ccc.jpg")
    oi_cfg["ood"]["n_sources"] = 4
    res = openimages.run(oi_cfg)
    assert res["skipped"] == {"bbb": "exif rotation", "ccc": "too small"} or set(
        res["skipped"].values()
    ) <= {"exif rotation", "too small"}
    assert res["images"] == 2


def test_stages_run_on_the_converted_file(oi_cfg):
    openimages.run(oi_cfg)
    res = sample.run(oi_cfg)
    assert res["splits"] == {"test": 3}
    plan.run(oi_cfg)
    oi_cfg["conditions"] = ["C0", "C1", "C4"]
    generate.run(oi_cfg, limit=2)
    from inlayfake.ledger import read_ledger
    from inlayfake.stages.common import ledger_path

    recs = list(read_ledger(ledger_path(oi_cfg)))
    assert recs and {r.source_dataset for r in recs} == {"openimages"}
    assert {r.split for r in recs} == {"test"}
    loaded = load_records(oi_cfg)
    r = next(x for x in loaded if x.condition.value == "C1")
    regions = {g["category"] for g in r.ignore_regions}
    assert {"person", "cup"} <= regions  # unverified classes: whole-image ignore regions
    whole = [g for g in r.ignore_regions if g["category"] == "person"][0]["bbox"]
    assert whole == [0.0, 0.0, float(r.width), float(r.height)]
