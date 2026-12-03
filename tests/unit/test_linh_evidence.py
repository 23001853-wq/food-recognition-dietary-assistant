"""Protect historical handoff provenance and never silently accept a damaged bundle."""

import gzip
import hashlib
import json
from pathlib import Path

import pytest

from food_assistant.data_pipeline.evidence import read_evidence_json


def test_historical_gzip_is_verified_without_restoring_old_path(tmp_path):
    bundle = tmp_path / "evidence/linh_v3/historical_79d72e1"
    bundle.mkdir(parents=True)
    original = "data/reports/old.json"
    content = b'{"scope": "historical", "count": 30}'
    packed = gzip.compress(content, mtime=0)
    (bundle / "old.json.gz").write_bytes(packed)
    index = {
        "files": [
            {
                "source_path": original,
                "stored_path": "old.json.gz",
                "encoding": "gzip",
                "source_sha256": hashlib.sha256(content).hexdigest(),
                "stored_sha256": hashlib.sha256(packed).hexdigest(),
            }
        ]
    }
    (bundle / "index.json").write_text(json.dumps(index), encoding="utf-8")
    assert read_evidence_json(Path(original), tmp_path)["count"] == 30
    assert not (tmp_path / original).exists()
    (bundle / "old.json.gz").write_bytes(packed + b"tampered")
    with pytest.raises(ValueError, match="storage checksum"):
        read_evidence_json(Path(original), tmp_path)


def test_current_explicit_evidence_takes_precedence(tmp_path):
    current = tmp_path / "new.json"
    current.write_text('{"scope": "current"}', encoding="utf-8")
    assert read_evidence_json(current)["scope"] == "current"


def test_historical_evidence_rejects_path_escape(tmp_path):
    bundle = tmp_path / "evidence/linh_v3/historical_79d72e1"
    bundle.mkdir(parents=True)
    (bundle / "index.json").write_text(
        json.dumps({"files": [{"source_path": "old.json", "stored_path": "../../escape.json"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes"):
        read_evidence_json(Path("old.json"), tmp_path)
