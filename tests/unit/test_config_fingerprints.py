"""Verify portable new config hashes and fail-closed compatibility for published artifacts."""

import hashlib
from itertools import product

import pytest

from food_assistant.data_pipeline.atomic import checkpoint_digest
from food_assistant.data_pipeline.fingerprints import (
    config_fingerprint,
    published_config_fingerprint,
)


@pytest.mark.parametrize("config_crlf,classes_crlf", list(product((False, True), repeat=2)))
def test_newline_variants_preserve_canonical_and_legacy_identity(
    tmp_path, config_crlf, classes_crlf
):
    config, classes = tmp_path / "config.yaml", tmp_path / "classes.yaml"
    a, b = b"seed: 42\nval_fraction: 0.1\n", b"classes:\n  - apple_pie\n  - pizza\n"
    config.write_bytes(a)
    classes.write_bytes(b)
    expected = config_fingerprint(config, classes)
    config.write_bytes(a.replace(b"\n", b"\r\n") if config_crlf else a)
    classes.write_bytes(b.replace(b"\n", b"\r\n") if classes_crlf else b)
    legacy = checkpoint_digest(
        {
            "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
            "class_selection_sha256": hashlib.sha256(classes.read_bytes()).hexdigest(),
        }
    )
    assert config_fingerprint(config, classes) == expected
    assert published_config_fingerprint(config, classes, legacy) == legacy
    # Read the exact same published hash after relocation to LF-only files.
    config.write_bytes(a)
    classes.write_bytes(b)
    assert published_config_fingerprint(config, classes, legacy) == legacy


@pytest.mark.parametrize("target", ["seed", "policy", "class_order"])
def test_legacy_compatibility_rejects_actual_content_changes(tmp_path, target):
    config, classes = tmp_path / "config.yaml", tmp_path / "classes.yaml"
    config.write_bytes(b"seed: 42\npolicy: quarantine_all\n")
    classes.write_bytes(b"classes: [apple_pie, pizza]\n")
    original = config_fingerprint(config, classes)
    if target == "class_order":
        classes.write_bytes(b"classes: [pizza, apple_pie]\n")
    else:
        config.write_bytes(
            config.read_bytes().replace(
                b"42" if target == "seed" else b"quarantine_all",
                b"43" if target == "seed" else b"retain",
            )
        )
    assert config_fingerprint(config, classes) != original
    with pytest.raises(ValueError, match="not only LF/CRLF"):
        published_config_fingerprint(config, classes, original)


def test_bom_is_canonical_without_mutating_files(tmp_path):
    config, classes = tmp_path / "config.yaml", tmp_path / "classes.yaml"
    config.write_bytes(b"seed: 42\n")
    classes.write_bytes(b"classes: [pizza]\n")
    expected = config_fingerprint(config, classes)
    config.write_bytes(b"\xef\xbb\xbfseed: 42\r\n")
    before = config.read_bytes()
    assert config_fingerprint(config, classes) == expected
    assert config.read_bytes() == before
