import json
from decimal import Decimal
from pathlib import Path

from food_assistant.nutrition.catalog import (
    NUTRIENTS,
    PORTIONS,
    identity,
    read_csv,
    validate_reference,
)
from food_assistant.ui.components import prediction_card

ROOT = Path(__file__).resolve().parents[2]


def test_v3_catalog_covers_every_label_without_editing_originals():
    base = ROOT / "data/nutrition"
    new = base / "v3"
    profiles = read_csv(new / "source_catalog.csv")
    mappings = read_csv(new / "curated_mapping.csv")
    for name, new_rows in (("source_catalog.csv", profiles), ("curated_mapping.csv", mappings)):
        original = read_csv(base / name)
        assert new_rows[: len(original)] == original

    classes = json.loads((ROOT / "staging/label_catalog_v3.json").read_text(encoding="utf-8"))
    keys = {row["class_key"] for row in classes["labels"]}
    assert len(keys) == len(mappings) == 101
    assert {row["dataset_key"] for row in mappings} == keys
    assert len({identity(row) for row in profiles}) == len(profiles)
    by_source = {identity(row): row for row in profiles}
    for mapping in mappings:
        assert mapping["is_default"] == "true"
        profile = by_source[identity(mapping)]
        validate_reference(profile)
        assert all(Decimal(profile[key]) >= 0 for key in NUTRIENTS)
        small, medium, large = (Decimal(profile[key]) for key in PORTIONS)
        assert 0 < small < medium < large


def test_prediction_table_preserves_tiny_scores_and_real_zeros(monkeypatch):
    captured = []
    monkeypatch.setattr(prediction_card.st, "subheader", lambda text: None)
    monkeypatch.setattr(prediction_card.st, "caption", lambda text: None)
    monkeypatch.setattr(prediction_card.st, "dataframe", lambda rows, **kw: captured.extend(rows))
    scores = [0.99999994, 6.2e-8, 0.0]
    prediction_card.render_predictions(
        {
            "is_mock": False,
            "predictions": [{"display_name_vi": "Món", "score": score} for score in scores],
        }
    )
    assert [float(row["Điểm xếp hạng"]) for row in captured] == scores
