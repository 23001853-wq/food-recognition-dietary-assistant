"""Verify SSCD-only provisioning and preflight without a CLIP dependency."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from food_assistant.v41 import kaggle

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/kaggle_visual_full_v41.py"


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_provision_downloads_once_and_rejects_corruption(tmp_path):
    """Cached SSCD weights must not redownload, and a changed file must be rejected."""
    spec = importlib.util.spec_from_file_location("remote_visual", SCRIPT)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    calls = []
    cfg = dict(sscd="sscd.pt", sscd_hash=hashlib.sha256(b"copy").hexdigest())

    def download(url, target, progress):
        calls.append(url)
        Path(target).write_bytes(b"copy")

    torch = SimpleNamespace(hub=SimpleNamespace(download_url_to_file=download))
    runner.provision_weights(cfg, tmp_path, torch, _digest)
    runner.provision_weights(cfg, tmp_path, torch, _digest)
    assert calls == [runner.SSCD_URL]
    (tmp_path / cfg["sscd"]).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checkpoint"):
        runner.provision_weights(cfg, tmp_path, torch, _digest)


def test_preflight_requires_only_sscd(tmp_path, monkeypatch):
    """Preflight must pass with CLIP unavailable and still reject changed SSCD weights."""
    monkeypatch.setitem(sys.modules, "clip", None)
    monkeypatch.setitem(sys.modules, "faiss", SimpleNamespace(IndexFlatIP=lambda size: None))
    monkeypatch.setattr(kaggle.importlib.metadata, "version", lambda name: "synthetic")
    monkeypatch.setattr(kaggle, "verify", lambda root: dict(fingerprint="synthetic"))
    monkeypatch.setattr(kaggle, "official", lambda cfg: (["pizza/1"], {}))
    configs = tmp_path / "configs/v41"
    configs.mkdir(parents=True)
    (configs / "local.json").write_text("{}")
    spec = dict(sscd="sscd.pt", sscd_hash=hashlib.sha256(b"copy").hexdigest())
    (configs / "visual.json").write_text(json.dumps(spec))
    (tmp_path / "inventory").mkdir()
    (tmp_path / "inventory/state.json").write_text("{}")
    (tmp_path / "sscd.pt").write_bytes(b"copy")
    assert kaggle.preflight(tmp_path, tmp_path, tmp_path, tmp_path)["sscd"] == "sscd.pt"
    (tmp_path / "sscd.pt").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="weights"):
        kaggle.preflight(tmp_path, tmp_path, tmp_path, tmp_path)
