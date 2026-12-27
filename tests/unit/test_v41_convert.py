"""Check SSCD review conversion for archived and current candidate records."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/convert_sscd_review_v41.py"


@pytest.mark.parametrize("legacy", [True, False])
def test_convert_merges_directed_pairs(tmp_path, legacy):
    """Both candidate formats must yield one record per pair with its label relation."""
    spec = importlib.util.spec_from_file_location("convert_review", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def entry(key, score):
        return [key, score] if legacy else dict(image_id=key, similarity=score)

    rows = [
        dict(image_id="pizza/1", candidates=[entry("sushi/2", 0.9)]),
        dict(image_id="sushi/2", candidates=[entry("pizza/1", 0.8)]),
    ]
    source = tmp_path / "review.json"
    source.write_text(json.dumps(dict(rows=rows, full=True)))
    result = module.convert(source, tmp_path / "out.json")
    assert result["directed_topk_candidates"] == 2
    assert result["unique_candidate_pairs"] == result["different_label_pairs"] == 1
    assert result["candidates"][0]["similarity"] == 0.9
