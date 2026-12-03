import hashlib

import numpy as np
import pytest
from PIL import Image

from food_assistant.ml import hog_cache


def test_interrupted_hog_extraction_reuses_completed_chunks(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = []
    for i in range(3):
        path = raw / f"{i}.jpg"
        Image.new("RGB", (16, 16), (i * 40, 20, 60)).save(path)
        rows.append(
            {"relative_path": path.name, "checksum": hashlib.sha256(path.read_bytes()).hexdigest()}
        )
    config = {
        "image_size": [16, 16],
        "hog": {"orientations": 9, "pixels_per_cell": [8, 8], "cells_per_block": [2, 2]},
        "hog_cache_chunk": 1,
    }
    extract = hog_cache.hog_features.extract_hog
    calls = 0

    def interrupt_second(image, options):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return extract(image, options)

    monkeypatch.setattr(hog_cache.hog_features, "extract_hog", interrupt_second)
    cache = tmp_path / "cache"
    with pytest.raises(KeyboardInterrupt):
        list(hog_cache.feature_chunks(cache, raw, "train", rows, config))
    assert len(list(cache.rglob("*.npz"))) == 1

    resumed_calls = 0

    def track(image, options):
        nonlocal resumed_calls
        resumed_calls += 1
        return extract(image, options)

    monkeypatch.setattr(hog_cache.hog_features, "extract_hog", track)
    matrix = hog_cache.materialize_chunks(
        hog_cache.feature_chunks(cache, raw, "train", rows, config), 3, np.float64
    )
    assert matrix.shape == (3, 36)
    assert resumed_calls == 2
    assert len(list(cache.rglob("*.npz"))) == 3
