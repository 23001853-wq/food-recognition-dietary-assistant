"""Test deterministic V4.1 stage contracts using synthetic inputs."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from food_assistant.v41.inventory import digest, official
from food_assistant.v41.kaggle import verify
from food_assistant.v41.masks import FOOD, extract, measures, save_manual
from food_assistant.v41.visual import neighbors, normalize


def test_pools(tmp_path):
    """Reject leaked IDs and drift in protected labels."""
    meta = tmp_path / "meta"
    meta.mkdir()
    cfg = dict(raw=str(tmp_path), v3=str(tmp_path), classes=1, train_per_class=1, test_per_class=1)
    (meta / "classes.txt").write_text("pizza")
    (meta / "train.txt").write_text("pizza/1")
    (meta / "test.txt").write_text("pizza/2")
    (tmp_path / "dataset_manifest.csv").write_text("image_id,split,checksum\npizza/1,train,x")
    test = tmp_path / "test.csv"
    test.write_text("image_id,class_key,split\npizza/2,pizza,test")
    assert official(cfg) == (["pizza/1"], {"pizza/1": "x"})
    test.write_text("image_id,class_key,split\npizza/2,pasta,test")
    with pytest.raises(ValueError, match="drift"):
        official(cfg)
    (meta / "test.txt").write_text("pizza/1")
    with pytest.raises(ValueError, match="leakage"):
        official(cfg)


def test_search():
    """Self must never be returned for tied vectors."""
    pytest.importorskip("faiss")
    hits = neighbors([[1, 0], [1, 0], [0, 1]], 1)
    assert hits[0] == [(1, 1.0)] and hits[1] == [(0, 1.0)]
    with pytest.raises(ValueError):
        neighbors(np.eye(2), 2)


def test_embedding_validation():
    """Reject empty SSCD vectors before similarity search."""
    with pytest.raises(ValueError):
        normalize([[0.0, 0.0]])


def test_masks(tmp_path):
    """Retain ignore semantics, plate leakage and disconnected regions."""
    metrics = measures([[1, 3], [255, 0]], [[1, 1], [1, 0]])
    assert metrics["iou"] == 0.5 and metrics["plate_leakage"] == 1
    assert measures([[255]], [[1]])["iou"] is None
    with pytest.raises(ValueError):
        measures([[1]], [[255]])
    folder = tmp_path / "draft"
    rings = [(FOOD, [(0, 0), (1, 0), (1, 1)])]
    save_manual(folder, "example", (2, 2), rings, "reviewer")
    assert json.loads((folder / "annotation.json").read_text())["review"] == "pending"
    with pytest.raises(FileExistsError):
        save_manual(folder, "example", (2, 2), rings, "reviewer")
    image = Image.new("RGB", (3, 3), "white")
    policy = dict(mode="mask", min_area=0.01, max_area=0.9, background=[0, 0, 0])
    crop, box, reason = extract(image, np.eye(3), policy)
    assert box == (0, 0, 3, 3) and crop.getpixel((1, 0)) == (0, 0, 0) and reason == "ok"
    for pred in (None, np.ones((3, 3)), np.zeros((3, 3)), np.eye(2)):
        assert extract(image, pred, policy)[0] is image


def test_package(tmp_path):
    """Reject changes to packaged members."""
    member = tmp_path / "code"
    member.write_text("revision")
    (tmp_path / "package.json").write_text(json.dumps({"files": {"code": digest(member)}}))
    verify(tmp_path)
    member.write_text("changed")
    with pytest.raises(ValueError):
        verify(tmp_path)


def test_notebooks():
    """Check all V4.1 cells for Python syntax and stale output."""
    for nb in Path("notebooks/kaggle/v4").glob("*.ipynb"):
        for cell in json.loads(nb.read_text(encoding="utf8"))["cells"]:
            if cell["cell_type"] == "code":
                assert not cell["outputs"]
                compile("".join(cell["source"]), str(nb), "exec")
