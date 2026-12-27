"""Check blind near-duplicate page generation with synthetic candidates."""

import importlib.util
from pathlib import Path

import pytest

from food_assistant.v41.review import DECISIONS

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/review_pairs_v43.py"
SPEC = importlib.util.spec_from_file_location("review_pairs_v43", SCRIPT)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def _row(a, b, score):
    return dict(image_a=a, image_b=b, similarity=str(score))


def test_selection_is_complete_distinct_and_deterministic():
    """Keep the boundary score, merge reversed pairs and drop lower scores."""
    rows = [_row(f"pizza/{n}", f"sushi/{n}", 0.6 + n / 100) for n in range(20)]
    rows += [_row("sushi/3", "pizza/3", 0.9), _row("pizza/50", "pizza/51", 0.5999)]
    pairs = module.select_pairs(rows, 0.6, 42)
    assert sorted(pairs) == sorted((f"pizza/{n}", f"sushi/{n}") for n in range(20))
    assert pairs == module.select_pairs(list(reversed(rows)), 0.6, 42)


def test_sample_respects_band_and_kept_images():
    """A band sample excludes its upper bound and any image removed from the release."""
    rows = [_row(f"pizza/{n}", f"sushi/{n}", 0.5 + n / 100) for n in range(11)]
    kept = {i for n in range(1, 11) for i in (f"pizza/{n}", f"sushi/{n}")}
    pairs = module.select_pairs(rows, 0.5, 42, 0.6, None, kept)
    assert sorted(pairs) == sorted((f"pizza/{n}", f"sushi/{n}") for n in range(1, 10))
    assert module.select_pairs(rows, 0.5, 42, 0.6, 4, kept) == pairs[:4]
    with pytest.raises(ValueError, match="Sample"):
        module.select_pairs(rows, 0.5, 42, 0.6, 10, kept)


def test_empty_selection_is_rejected():
    """An empty questionnaire must not be published."""
    with pytest.raises(ValueError, match="distinct"):
        module.select_pairs([_row("pizza/1", "pizza/2", 0.1)], 0.6, 42)


def test_page_offers_every_decision_and_hides_scores(tmp_path):
    """All supported decisions are available while similarity stays hidden."""
    page = module.build([("pizza/1", "sushi/2")], tmp_path)
    assert all(f"'{decision}'" in page for decision in DECISIONS)
    assert "similarity" not in page
    assert not any(token in page for token in ("CASE_DATA", "BASE_URI", "STORE_KEY", "EXPORT_NAME"))
