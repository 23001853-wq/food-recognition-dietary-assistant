"""A 101-output V2 model must never be certified as a trained V3 release."""

import hashlib
import json

import pytest

from scripts.check_v3_integration import checkpoint_smoke


@pytest.mark.parametrize("mismatch", ["version", "manifest", "labels", "untrained"])
def test_checkpoint_smoke_blocks_incompatible_release_before_weight_load(tmp_path, mismatch):
    manifest = tmp_path / "manifest.csv"
    manifest.write_bytes(b"frozen-manifest\n")
    labels = {"dataset_version": "v3", "labels": [{"class_id": 0, "class_key": "dish"}]}
    config = {
        "dataset_version": "v3",
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "trained": True,
    }
    artifact_labels = json.loads(json.dumps(labels))
    if mismatch == "version":
        config["dataset_version"] = "food101-101-v2"
    elif mismatch == "manifest":
        config["manifest_sha256"] = "0" * 64
    elif mismatch == "labels":
        artifact_labels["labels"][0]["class_key"] = "other_dish"
    else:
        config["trained"] = False
    release = tmp_path / "release"
    release.mkdir()
    (release / "model_config.json").write_text(json.dumps(config), encoding="utf-8")
    (release / "labels.json").write_text(json.dumps(artifact_labels), encoding="utf-8")
    result = checkpoint_smoke(release, labels, manifest, tmp_path, [])
    assert result["status"] == "BLOCKED"
    assert not (release / "model.pth").exists()
