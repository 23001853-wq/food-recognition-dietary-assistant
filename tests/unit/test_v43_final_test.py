"""Synthetic tests for the one-time v4.3 Test scoring."""

import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
from PIL import Image

from food_assistant.ml.model_factory import create_model
from food_assistant.ml.train_utils import save_checkpoint

SPEC = importlib.util.spec_from_file_location("final_test_v43", "scripts/final_test_v43.py")
final = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(final)
FIELDS = ("image_id", "relative_path", "class_id", "split", "checksum", "pixel_hash")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def cfg(tmp_path):
    """Build a two-class release, an untrained model and its recorded val metrics."""
    rows = []
    for number, split in enumerate(("train", "val", "test")):
        for class_id, name in enumerate(("a", "b")):
            path = tmp_path / f"raw/images/{name}/{number}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 64), (80 * number, 200 * class_id, 50)).save(path)
            relative = f"images/{name}/{number}.jpg"
            values = (f"{name}/{number}", relative, class_id, split, sha(path), "")
            rows.append(dict(zip(FIELDS, values), duplicate_group_id=""))
    release, run = tmp_path / "release", tmp_path / "model"
    release.mkdir()
    (run / "run").mkdir(parents=True)
    (release / "manifest.json").write_text(json.dumps(rows))
    with (run / "trainval.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(r for r in rows if r["split"] != "test")
    model_cfg = dict(
        model="mobilenet_v3_large",
        labels=["a", "b"],
        smoke=False,
        split_manifest_sha256=sha(release / "manifest.json"),
        frozen_manifest=sha(run / "trainval.csv"),
        region=dict(mode="rgb", min_area=0.01, max_area=0.95, background=[128] * 3),
        preprocessing=dict(
            resize=64, crop=64, interpolation="bilinear", mean=[0.5] * 3, std=[0.5] * 3
        ),
    )
    (run / "run/config.json").write_text(json.dumps(model_cfg))
    model = create_model("mobilenet_v3_large", 2, pretrained=False)
    save_checkpoint(dict(model=model.state_dict()), run / "run/best.pth")
    (run / "run/metrics.json").write_text(json.dumps(dict(top1_accuracy=0.5, macro_f1=0.5)))
    return dict(
        release=str(release),
        manifest_sha256=sha(release / "manifest.json"),
        raw=str(tmp_path / "raw"),
        run=str(run),
        best_sha256=sha(run / "run/best.pth"),
        output=str(tmp_path / "out"),
        rehearsal_tolerance=1.0,
    )


def test_test_is_scored_once_and_only_after_rehearsal(cfg):
    """Test needs a matching rehearsal, and a second scoring is refused."""
    with pytest.raises(FileNotFoundError):
        final.score(cfg, "test")
    final.score(cfg, "val")
    with pytest.raises(ValueError, match="Rehearse"):
        final.score(dict(cfg, selection="other"), "test")
    assert not (Path(cfg["output"]) / "test_attempt.json").exists()
    assert final.score(cfg, "test")["sample_count"] == 2
    for split in ("test", "val"):
        with pytest.raises(FileExistsError, match="already scored"):
            final.score(cfg, split)


def test_interrupted_attempt_can_only_be_finished_unchanged(cfg, monkeypatch):
    """A crash before any score keeps the claim for the same model and script."""
    final.score(cfg, "val")
    with monkeypatch.context() as patch:
        patch.setattr(final, "predict", lambda *_: (_ for _ in ()).throw(RuntimeError("crash")))
        with pytest.raises(RuntimeError):
            final.score(cfg, "test")
    changed = dict(cfg, selection="other")
    final.score(changed, "val")
    with pytest.raises(ValueError, match="Another Test attempt"):
        final.score(changed, "test")
    final.score(cfg, "val")
    assert final.score(cfg, "test")["sample_count"] == 2


def test_changed_inputs_and_wrong_rehearsal_are_rejected(cfg):
    """A different model, a changed image or a val mismatch stops scoring."""
    with pytest.raises(ValueError, match="frozen selection"):
        final.prepare(dict(cfg, best_sha256="0"), "test")
    with pytest.raises(ValueError, match="Rehearsal"):
        final.score(dict(cfg, rehearsal_tolerance=-1), "val")
    Path(cfg["raw"], "images/a/2.jpg").write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        final.prepare(cfg, "test")


def test_summary_matches_hand_computed_values():
    """Top-1, top-5 and per-class values follow the ranked predictions."""
    rows = [dict(class_id=c) for c in (0, 0, 1, 1)]
    result = final.summarize(rows, [[0, 1], [1, 0], [1, 0], [1, 2]], ["a", "b", "c"])
    assert result["top1_accuracy"] == 0.75 and result["top5_accuracy"] == 1.0
    assert result["per_class"]["a"]["recall"] == 0.5
    assert result["per_class"]["b"]["precision"] == pytest.approx(2 / 3)
    low, high = result["top1_interval_95"]
    assert low < 0.75 < high
