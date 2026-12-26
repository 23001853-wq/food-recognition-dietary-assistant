"""Check byte preservation and Test isolation with a synthetic source archive."""

import hashlib
import zipfile

import pytest

from food_assistant.v41.raw_cache import materialize_train_cache


@pytest.fixture
def source(tmp_path):
    """Create synthetic payload bytes, without claiming image or annotation ground truth."""
    raw = tmp_path / "original"
    (raw / "meta").mkdir(parents=True)
    for name, contents in {
        "classes.txt": "pizza",
        "train.txt": "pizza/1",
        "test.txt": "pizza/2",
    }.items():
        (raw / "meta" / name).write_text(contents)
    archive = tmp_path / "source.zip"
    payload = b"synthetic train byte fixture"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("food-101/images/pizza/1.jpg", payload)
        output.writestr("food-101/images/pizza/2.jpg", b"must not be extracted")
    return raw, archive, {"pizza/1": hashlib.sha256(payload).hexdigest()}, payload


def test_cache_preserves_bytes_and_excludes_test(source, tmp_path):
    """Train bytes and official metadata survive caching while Test images remain absent."""
    raw, archive, expected, payload = source
    target = tmp_path / "cache"
    assert materialize_train_cache(raw, archive, target, expected) == target
    assert (target / "images/pizza/1.jpg").read_bytes() == payload
    assert not (target / "images/pizza/2.jpg").exists()
    assert (target / "meta/test.txt").read_bytes() == (raw / "meta/test.txt").read_bytes()
    assert materialize_train_cache(raw, archive, target, expected) == target


def test_cache_rejects_corruption_without_publication(source, tmp_path):
    """A mismatched archive payload must not create a published cache directory."""
    raw, archive, expected, _ = source
    expected["pizza/1"] = "invalid"
    with pytest.raises(ValueError, match="differs"):
        materialize_train_cache(raw, archive, tmp_path / "cache", expected)
    assert not (tmp_path / "cache").exists()
