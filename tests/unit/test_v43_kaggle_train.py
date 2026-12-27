"""Check payload discovery and weight approval in the Kaggle training runner."""

import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

from food_assistant.v41.training import cosine_lr

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/kaggle_train_v43.py"
SPEC = importlib.util.spec_from_file_location("kaggle_train_v43", SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_payload_is_found_zipped_or_extracted(tmp_path):
    """Kaggle may keep payload.zip or expose its extracted members."""
    zipped, extracted = tmp_path / "zipped", tmp_path / "extracted"
    zipped.mkdir()
    (extracted / "payload/configs/v43").mkdir(parents=True)
    (extracted / "payload/package.json").write_text("{}")
    (extracted / "payload/configs/v43/training.json").write_text("{}")
    with zipfile.ZipFile(zipped / "payload.zip", "w") as archive:
        archive.writestr("configs/v43/training.json", "{}")
    for name, source in (("a", zipped), ("b", extracted)):
        root = runner.unpack(source, tmp_path / name)
        assert (root / "configs/v43/training.json").is_file()
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="exactly one"):
        runner.unpack(tmp_path / "empty", tmp_path / "c")


def test_unsafe_archive_is_rejected(tmp_path):
    """Archive members cannot escape the destination."""
    (tmp_path / "in").mkdir()
    with zipfile.ZipFile(tmp_path / "in/payload.zip", "w") as archive:
        archive.writestr("../escape.txt", "x")
    with pytest.raises(ValueError, match="Unsafe"):
        runner.unpack(tmp_path / "in", tmp_path / "out")


def test_only_approved_weights_are_used(tmp_path, monkeypatch):
    """Mounted or downloaded files must match the approved digest."""
    calls = []

    def download(url, target, progress):
        calls.append(url)
        Path(target).write_bytes(b"official")

    monkeypatch.setattr("torch.hub.download_url_to_file", download)
    cache = tmp_path / "cache"
    path = tmp_path / runner.WEIGHT_FILES["efficientnet_b0"]
    path.write_bytes(b"weights")
    good = hashlib.sha256(b"weights").hexdigest()
    assert runner.find_weights(tmp_path, "efficientnet_b0", good) == path
    official = hashlib.sha256(b"official").hexdigest()
    assert runner.find_weights(tmp_path / "x", "resnet50", official, cache).parent == cache
    assert calls == ["https://download.pytorch.org/models/resnet50-0676ba61.pth"]
    with pytest.raises(ValueError, match="Unexpected"):
        runner.find_weights(tmp_path, "efficientnet_b0", "0" * 64, cache)


def test_training_configuration_selects_regrouped_release():
    """The formal job must opt in to the V4.3 split and keep the approved duplicate policy."""
    settings = json.loads((SCRIPT.parents[1] / "configs/v43/training.json").read_text("utf-8"))
    assert settings["job"]["split_policy"] == "regrouped" and not settings["job"]["smoke"]
    assert settings["duplicates"]["automatic_threshold"] == 0.7
    assert set(settings["models"]) == set(settings["weights_sha256"]) == set(runner.WEIGHT_FILES)
    assert settings["job"]["patience"] >= settings["job"]["epochs"]


def test_cosine_rate_decays_from_base_to_zero():
    """The schedule starts at the base rate, halves midway and never increases."""
    rates = [cosine_lr(0.1, step, 10) for step in range(11)]
    assert rates[0] == 0.1 and rates[5] == pytest.approx(0.05) and rates[10] == pytest.approx(0)
    assert rates == sorted(rates, reverse=True)
