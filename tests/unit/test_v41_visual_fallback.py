"""Test opt-in CPU fallback with synthetic inputs, preserving all inventory checks."""

import json

import pytest
import torch

from food_assistant.v41 import visual


@pytest.fixture
def basic(monkeypatch, tmp_path):
    """Provide synthetic official membership without loading any pretrained network."""
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "classes.txt").write_text("pizza")
    cfg = dict(raw=str(tmp_path), inventory=str(tmp_path / "inventory"))
    monkeypatch.setattr(visual, "official", lambda config: (["pizza/1"], {}))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    return cfg, tmp_path


def test_full_cpu_requires_explicit_opt_in(basic):
    """Default behavior continues to refuse full CPU execution."""
    cfg, folder = basic
    with pytest.raises(RuntimeError, match="Kaggle GPU"):
        visual.run(cfg, folder, folder / "output", full=True)


def test_cpu_opt_in_preserves_inventory_validation(basic):
    """CPU authorization must not let a missing full inventory pass validation."""
    cfg, folder = basic
    with pytest.raises(FileNotFoundError, match="state.json"):
        visual.run(cfg, folder, folder / "output", full=True, allow_cpu_full=True)


def test_cpu_opt_in_rejects_incomplete_inventory(basic):
    """A pilot inventory cannot be reported as a full extraction after opting in."""
    cfg, folder = basic
    inventory = folder / "inventory"
    inventory.mkdir()
    (inventory / "state.json").write_text(json.dumps(dict(sample=True, complete=False)))
    with pytest.raises(ValueError, match="Incomplete inventory"):
        visual.run(cfg, folder, folder / "output", full=True, allow_cpu_full=True)
