"""Robustness variants: geometry, encodings and labels of the derived ledger (CPU, synthetic)."""

import numpy as np
import pytest
from PIL import Image

from inlayfake.edit.encode import load_rgb
from inlayfake.ledger import read_ledger
from inlayfake.stages import generate, plan, postproc, sample


def test_parse_variant():
    assert postproc.parse_variant("jpeg75") == {"kind": "jpeg", "quality": 75}
    assert postproc.parse_variant("resize0.5") == {"kind": "resize", "scale": 0.5}
    assert postproc.parse_variant("blur1.0") == {"kind": "blur", "sigma": 1.0}
    assert postproc.parse_variant("screenshot") == {"kind": "screenshot", "scale": 0.8}
    with pytest.raises(ValueError):
        postproc.parse_variant("sepia")


def test_apply_variant_geometry():
    arr = np.random.default_rng(0).integers(0, 255, (100, 60, 3), dtype=np.uint8)
    half, _ = postproc.apply_variant(arr, {"kind": "resize", "scale": 0.5})
    assert half.shape == (50, 30, 3)
    shot, ext = postproc.apply_variant(arr, {"kind": "screenshot", "scale": 0.8})
    assert shot.shape == (80, 48, 3) and ext == "png"
    blur, _ = postproc.apply_variant(arr, {"kind": "blur", "sigma": 1.0})
    assert blur.shape == arr.shape and blur.astype(float).std() < arr.astype(float).std()
    assert postproc.scaled_size(60, 100, {"kind": "jpeg", "quality": 75}) == (60, 100)
    assert postproc.scaled_size(60, 100, {"kind": "resize", "scale": 0.5}) == (30, 50)


def test_derived_benchmark(cfg, tmp_path):
    sample.run(cfg)
    plan.run(cfg)
    generate.run(cfg)
    cfg["postproc"] = {
        "out_dir": str(tmp_path / "post"),
        "splits": ["train", "val", "test"],  # the synthetic sample has few test photos
        "conditions": ["C1", "C4"],
        "variants": ["jpeg50", "resize0.5", "screenshot"],
    }
    # the generated ledger is the verified one in this dry run
    res = postproc.run(cfg)
    recs = list(read_ledger(tmp_path / "post" / "ledger.jsonl"))
    assert res["records"] == len(recs) > 0
    src = {r.image_id: r for r in read_ledger(tmp_path / "work" / "ledger_generated.jsonl")}
    for r in recs:
        orig = src[r.image_id.split("__pp-")[0]]
        sx, sy = r.width / orig.width, r.height / orig.height
        assert r.postproc["variant"] == r.image_id.split("__pp-")[1]
        assert [i.origin for i in r.instances] == [i.origin for i in orig.instances]
        for a, b in zip(r.instances, orig.instances, strict=True):
            assert a.bbox == pytest.approx(
                [b.bbox[0] * sx, b.bbox[1] * sy, b.bbox[2] * sx, b.bbox[3] * sy]
            )
            m = np.asarray(Image.open(a.mask_path))  # masks follow the image size
            assert m.shape == (r.height, r.width)
        im = Image.open(r.path)
        assert im.size == (r.width, r.height)
        if r.postproc["kind"] == "screenshot":
            assert im.format == "PNG"
        else:
            assert im.format == "JPEG"
    jpeg50 = [r for r in recs if r.postproc["kind"] == "jpeg"]
    # the derived image really is a lossier re-encoding of the benchmark image
    r = jpeg50[0]
    a, b = load_rgb(r.path), load_rgb(src[r.image_id.split("__pp-")[0]].path)
    assert a.shape == b.shape and not np.array_equal(a, b)
    # resumable: a second run writes no image
    assert postproc.run(cfg)["images_written"] == 0
