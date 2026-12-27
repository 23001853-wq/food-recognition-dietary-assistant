"""Check release safety with synthetic metadata, without opening Food-101 images."""

from copy import deepcopy

import pytest

from food_assistant.v41.freeze import check_snapshot, publish


@pytest.fixture
def fixture():
    """Represent one class with independent Train, Validation and official Test records."""
    records = [
        dict(
            image_id=f"pizza/{index}",
            relative_path=f"images/pizza/{index}.jpg",
            class_id=0,
            class_key="pizza",
            checksum=f"file{index}",
            pixel_hash=f"pixel{index}",
            split=split,
        )
        for index, split in enumerate(("train", "val", "test"))
    ]
    inventory = {
        row["image_id"]: dict(
            relative_path=row["relative_path"],
            file_hash=row["checksum"],
            pixel_hash=row["pixel_hash"],
        )
        for row in records
        if row["split"] != "test"
    }
    return records, [deepcopy(records[-1])], inventory


def test_valid_snapshot(fixture):
    """Count retained records and keep the incomplete deep-audit status explicit."""
    rows, test, inventory = fixture
    result = check_snapshot(rows, test, inventory, [], ["pizza"], set())
    assert result["counts"] == dict(train=1, val=1, test=1)
    assert result["official_test_unchanged"]
    assert result["near_duplicate_audit"] == "INCOMPLETE"


@pytest.mark.parametrize("change", ["test", "pixel", "development", "accounting", "mapping"])
def test_reject_invalid_snapshot(fixture, change):
    """Reject Test alteration, repeated pixels, development leakage and coverage drift."""
    rows, test, inventory = fixture
    development = set()
    if change == "test":
        rows[-1]["checksum"] = "changed"
    elif change == "pixel":
        rows[1]["pixel_hash"] = rows[0]["pixel_hash"]
        inventory[rows[1]["image_id"]]["pixel_hash"] = rows[0]["pixel_hash"]
    elif change == "development":
        development.add(rows[1]["image_id"])
    elif change == "accounting":
        inventory["pizza/extra"] = inventory[rows[0]["image_id"]]
    else:
        rows[0]["class_id"] = 7
    with pytest.raises(ValueError):
        check_snapshot(rows, test, inventory, [], ["pizza"], development)


def test_reject_unknown_exclusion(fixture):
    """Forbid an undocumented decision from removing a retained image."""
    rows, test, inventory = fixture
    extra = "pizza/3"
    inventory[extra] = dict(inventory[rows[0]["image_id"]])
    with pytest.raises(ValueError, match="Unknown exclusion"):
        check_snapshot(
            rows, test, inventory, [dict(image_id=extra, reason="model_guess")], ["pizza"], set()
        )


def test_existing_release_is_immutable(tmp_path):
    """Refuse to overwrite an existing published directory before loading inputs."""
    with pytest.raises(FileExistsError):
        publish(dict(target=str(tmp_path), source="unused"), {})
