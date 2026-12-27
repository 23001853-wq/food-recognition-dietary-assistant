"""Test the local demo's protected input boundary and reference lookups."""

import csv
import json

import pytest
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

from food_assistant.config import PROJECT_ROOT
from food_assistant.v41.demo import DEFAULT_EXPORT, examples, load_demo, rank, references
from food_assistant.v41.inventory import digest


def test_demo_rejects_tampered_weights(tmp_path):
    """Never deserialize a checkpoint when the recorded digest differs."""
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "best.pth").write_bytes(b"modified")
    hashes = {"config.json": digest(tmp_path / "config.json"), "best.pth": "invalid"}
    (tmp_path / "export.json").write_text(json.dumps({"checksums": hashes}))
    with pytest.raises(ValueError, match="integrity"):
        load_demo(tmp_path)


def test_only_official_train_validation_examples(tmp_path):
    """Exclude Test and mismatched paths even when a CSV entry says validation."""
    images = tmp_path / "images/pizza"
    images.mkdir(parents=True)
    data = images / "1.jpg"
    Image.new("RGB", (8, 8)).save(data)
    (tmp_path / "train.txt").write_text("pizza/1\npizza/2\n")
    (tmp_path / "test.txt").write_text("pizza/3\n")
    manifest = tmp_path / "manifest.csv"
    cfg = {"manifest": manifest, "raw": tmp_path, "labels": ["pizza"]}
    with manifest.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["image_id", "relative_path", "class_id", "split", "checksum"])
        writer.writerow(["pizza/3", "images/pizza/1.jpg", 0, "val", digest(data)])
        writer.writerow(["pizza/2", "images/pizza/1.jpg", 0, "val", digest(data)])
        out.flush()
        assert examples(cfg, tmp_path) == {}
        writer.writerow(["pizza/1", "images/pizza/1.jpg", 0, "val", digest(data)])
    assert examples(cfg, tmp_path) == {"pizza": data}


def test_demo_ranking_and_catalog():
    """Map model scores to label order and avoid invented nutrition for unknown classes."""
    cfg = {"labels": ["pizza", "sushi"], "region": {"mode": "rgb"}}
    transform = torch.nn.Identity()
    scores = rank(torch.tensor([0.0, 1.0]), (cfg, torch.nn.Identity(), transform))
    assert [name for name, _ in scores] == ["sushi", "pizza"]
    assert sum(score for _, score in scores) == pytest.approx(1.0)
    catalog = references()
    assert "unknown" not in catalog
    assert catalog["pizza"]["source_record_id"] == "170317"


@pytest.mark.skipif(not (DEFAULT_EXPORT / "export.json").is_file(), reason="Export unavailable")
def test_streamlit_real_checkpoint():
    """Exercise two real validation images, prediction ranking and reference display."""
    app = AppTest.from_file(str(PROJECT_ROOT / "scripts/demo_v41.py"), default_timeout=120).run()
    assert not app.exception and not app.error
    assert len(app.get("progress")) == 3
    assert len(app.metric) == 4
    previous = app.session_state.sample
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert app.session_state.sample != previous and len(app.get("progress")) == 3
    cfg = json.loads((DEFAULT_EXPORT / "config.json").read_text())
    sample = examples(cfg)["pizza"]
    app.file_uploader[0].upload(sample.name, sample.read_bytes(), "image/jpeg").run()
    assert not app.exception and not app.error
    assert len(app.get("progress")) == 3 and len(app.metric) == 4
    app.file_uploader[0].clear().upload("bad.jpg", b"not image data", "image/jpeg").run()
    assert not app.exception and app.error and not app.metric
