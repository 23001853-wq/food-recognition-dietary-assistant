"""Keep full-inference accounting separate from independent duplicate evaluation."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/summarize_full_visual_v41.py"


@pytest.mark.parametrize("legacy", [True, False])
def test_full_summary_distinguishes_groups_and_pairs(legacy):
    """Three same-pixel images are one group with three pairs, not three groups."""
    spec = importlib.util.spec_from_file_location("full_summary", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ids = [f"pizza/{i}" for i in range(3)]
    rows = [
        dict(
            image_id=key,
            candidates=[
                [other, 1.0] if legacy else dict(image_id=other, similarity=1.0)
                for other in ids
                if other != key
            ],
        )
        for key in ids
    ]
    review = dict(rows=rows, full=True, device="synthetic", seconds=0, dimensions=2)
    result = module.summarize(review, ids, [ids])
    assert result["pixel_reference_groups"] == 1
    assert result["pixel_reference_pairs"] == result["known_pixel_pairs_retrieved"] == 3
    assert result["directed_topk_links"] == 6
    assert result["unique_neighbor_pairs"] == 3
    assert result["dataset_duplicate_precision"] is None
    with pytest.raises(ValueError, match="complete ordered"):
        module.summarize(review, ids[:-1], [ids])
