"""Stage `postproc` (ARCHITECTURE §3.10, H4 post-processing axis): robustness variants of the test
images, as a separate benchmark folder that the other stages read like any ledger.

For every image of the ``postproc.splits`` (test) in the config's conditions (C1–C4: C0 is not the
benchmark encoding) and every variant in ``postproc.variants``:

  jpeg<q>          re-saved as JPEG at quality q (4:4:4, as the benchmark policy; only q changes)
  resize<f>        both sides x f (bicubic, antialiased), saved with the benchmark policy
  blur<s>          Gaussian blur with standard deviation s px, saved with the benchmark policy
  screenshot       both sides x 0.8, saved as PNG

The derived ledger (``postproc.out_dir``/ledger.jsonl) holds one record per derived image with the
final labels of the source record (audit decisions already applied: the derived config points
``audit.decisions`` at an empty file) and ``postproc`` set. Boxes are scaled with the image and the
instance masks are re-written at the new size (nearest neighbour), so ``detect`` and ``forensics``
run on it unchanged. The model still sees only the final pixels (golden rule 3). Resumable: an
image that exists is kept.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from tqdm import tqdm

from inlayfake.edit.encode import load_rgb, save_policy, sha256_file
from inlayfake.ledger import Instance, write_ledger
from inlayfake.runlog import write_run_info
from inlayfake.stages.common import load_coco, load_records


def parse_variant(name: str) -> dict:
    """``jpeg75`` -> {"kind": "jpeg", "quality": 75}; ``resize0.5``; ``blur1.0``; ``screenshot``."""
    if name == "screenshot":
        return {"kind": "screenshot", "scale": 0.8}
    for kind, key, cast in (
        ("jpeg", "quality", int),
        ("resize", "scale", float),
        ("blur", "sigma", float),
    ):
        if name.startswith(kind) and name[len(kind) :]:
            return {"kind": kind, key: cast(name[len(kind) :])}
    raise ValueError(f"unknown postproc variant {name!r}")


def apply_variant(arr: np.ndarray, spec: dict) -> tuple[np.ndarray, str]:
    """(new RGB uint8 array, file extension). JPEG variants are written by the caller."""
    kind = spec["kind"]
    if kind == "jpeg":
        return arr, "jpg"
    if kind in ("resize", "screenshot"):
        s = spec["scale"]
        h, w = arr.shape[:2]
        im = Image.fromarray(arr).resize(
            (max(round(w * s), 1), max(round(h * s), 1)), Image.BICUBIC
        )
        return np.asarray(im), "png" if kind == "screenshot" else "jpg"
    if kind == "blur":
        return np.asarray(
            Image.fromarray(arr).filter(ImageFilter.GaussianBlur(spec["sigma"]))
        ), "jpg"
    raise ValueError(kind)


def scaled_size(w: int, h: int, spec: dict) -> tuple[int, int]:
    s = spec.get("scale", 1.0)
    return (max(round(w * s), 1), max(round(h * s), 1)) if s != 1.0 else (w, h)


def scale_box(box: list[float], sx: float, sy: float) -> list[float]:
    x, y, w, h = box
    return [x * sx, y * sy, w * sx, h * sy]


def derive_record(rec, name: str, spec: dict, path: Path, size: tuple[int, int], mask_paths: dict):
    """The derived ImageRecord: same labels, boxes scaled to ``size``, masks at ``mask_paths``."""
    sx, sy = size[0] / rec.width, size[1] / rec.height
    insts = [
        Instance(
            i.instance_id,
            i.category,
            scale_box(i.bbox, sx, sy),
            i.origin,
            i.visible_fraction,
            i.iscrowd,
            mask_paths.get(i.instance_id),
        )
        for i in rec.instances
    ]
    ignore = [
        {"category": g["category"], "bbox": scale_box(g["bbox"], sx, sy)}
        for g in rec.ignore_regions
    ]
    edit = None
    if rec.edit is not None:  # labels and box only; mask files of the source are not carried over
        edit = replace(
            rec.edit,
            plan_box=scale_box(rec.edit.plan_box, sx, sy),
            crop_box=None,
            intended_mask_path=None,
            actual_mask_path=None,
        )
    return replace(
        rec,
        image_id=f"{rec.image_id}__pp-{name}",
        path=str(path),
        width=size[0],
        height=size[1],
        sha256=sha256_file(path),
        edit=edit,
        instances=insts,
        ignore_regions=ignore,
        postproc={"variant": name, **spec},
    )


def run(cfg: dict) -> dict:
    from inlayfake.stages.forensics import _instance_masks

    pcfg = cfg["postproc"]
    out_dir = Path(pcfg["out_dir"])
    variants = {v: parse_variant(v) for v in pcfg["variants"]}
    recs = [
        r
        for r in load_records(cfg)
        if r.split in set(pcfg["splits"]) and r.condition.value in set(pcfg["conditions"])
    ]
    index = load_coco(cfg)
    (out_dir / "audit_decisions.csv").parent.mkdir(parents=True, exist_ok=True)
    dec = out_dir / "audit_decisions.csv"  # empty: labels are final, see the module docstring
    if not dec.exists():
        dec.write_text("source_id,candidate_id,category,x,y,w,h,decision\n", encoding="utf-8")
    derived, made = [], 0
    for rec in tqdm(recs, desc="postproc"):
        arr, masks = None, None
        for name, spec in variants.items():
            ext = "png" if spec["kind"] == "screenshot" else "jpg"
            path = out_dir / "images" / name / f"{rec.image_id}.{ext}"
            size = scaled_size(rec.width, rec.height, spec)
            tag = f"{size[0]}x{size[1]}"
            mask_dir = out_dir / "masks" / tag
            if arr is None:
                arr = load_rgb(rec.path)
                masks = _instance_masks(rec, index, arr.shape[:2])
            mask_paths = {}
            for iid, m in masks.items():
                mp = mask_dir / f"{rec.image_id}__{iid.replace(':', '-')}.png"
                if not mp.exists():
                    mp.parent.mkdir(parents=True, exist_ok=True)
                    im = Image.fromarray(m.astype(np.uint8) * 255)
                    if size != (rec.width, rec.height):
                        im = im.resize(size, Image.NEAREST)
                    im.save(mp)
                mask_paths[iid] = str(mp)
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                new, _ = apply_variant(arr, spec)
                if spec["kind"] == "jpeg":
                    save_policy(new, path, {**cfg["encoding"], "quality": spec["quality"]})
                elif spec["kind"] == "screenshot":
                    Image.fromarray(new).save(path, format="PNG")
                else:
                    save_policy(new, path, cfg["encoding"])
                made += 1
            derived.append(derive_record(rec, name, spec, path, size, mask_paths))
    n = write_ledger(derived, out_dir / "ledger.jsonl")
    write_run_info(
        out_dir, "postproc", cfg, {"records": n, "images_written": made, "variants": list(variants)}
    )
    return {"records": n, "images_written": made, "out_dir": out_dir.as_posix()}
