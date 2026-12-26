"""Protect automatic development runs from leakage and artifact drift."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from food_assistant.v41.index import load_index, save_index
from food_assistant.v41.jobs import STAGES, run_job
from food_assistant.v41.training import validate

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "artifacts/reports/v41/deadline/efficientnet_b0/config.json"


def test_persistent_index_rejects_tampering(tmp_path):
    """Check retrieval survives serialization and corrupted ID mappings are rejected."""
    target = tmp_path / "index"
    vectors = np.eye(3, dtype=np.float32)
    save_index(target, ["a", "b", "c"], vectors, "fixture")
    index, ids = load_index(target, "fixture")
    assert ids == ["a", "b", "c"]
    assert index.search(vectors, 1)[1].ravel().tolist() == [0, 1, 2]
    with pytest.raises(ValueError, match="model"):
        load_index(target, "changed")
    (target / "ids.json").write_text('["a","b","x"]')
    with pytest.raises(ValueError, match="Corrupt"):
        load_index(target, "fixture")


@pytest.mark.skipif(not DEMO.exists(), reason="Requires local real-data demo")
def test_training_rejects_protected_test_id(tmp_path):
    """Prevent substituting a genuine Test image into a development CSV."""
    cfg = json.loads(DEMO.read_text())
    with Path(cfg["manifest"]).open() as stream:
        rows = list(csv.DictReader(stream))
    root = Path(cfg["raw"])
    rows[0]["image_id"] = (root / "meta/test.txt").read_text().splitlines()[0]
    target = tmp_path / "changed.csv"
    with target.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="official training pool"):
        validate(dict(cfg, manifest=str(target)))


def test_notebooks_compile_and_dispatch_stages():
    """Compile every Kaggle code cell and bind the ten notebooks to stage names."""
    notebooks = sorted((ROOT / "notebooks/kaggle/v4").glob("*.ipynb"))
    assert len(notebooks) == len(STAGES)
    for notebook, stage in zip(notebooks, STAGES, strict=True):
        document = json.loads(notebook.read_text())
        source = "\n".join(
            "".join(c["source"]) for c in document["cells"] if c["cell_type"] == "code"
        )
        compile(source, str(notebook), "exec")
        assert f'run_job("{stage}"' in source


def test_kaggle_failure_keeps_evidence(tmp_path):
    """Persist failure details when a real mounted package is unavailable."""
    target = tmp_path / "job"
    with pytest.raises(FileNotFoundError):
        run_job("preflight", ROOT, {"device": "cpu"}, target)
    report = json.loads((target / "run_report.json").read_text())
    assert report["status"] == "FAIL"
    assert report["persistence"] == "UNVERIFIED"
    assert "FileNotFoundError" in report["error"]
