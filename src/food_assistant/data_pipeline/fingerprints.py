"""Portable config identities with strict, read-only legacy line-ending compatibility."""

import hashlib
from itertools import product
from pathlib import Path

from food_assistant.data_pipeline.atomic import checkpoint_digest

FINGERPRINT_SCHEME = "utf8-lf-v1"


def normalized_config_bytes(path: Path) -> bytes:
    """Normalize UTF-8 BOM and newlines only; preserve every other content byte."""
    text = Path(path).read_bytes().decode("utf-8-sig")
    return text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")


def config_fingerprint(config_path: Path, classes_path: Path) -> str:
    """Bind both config and ordered class-list content, independent of host newlines."""
    return checkpoint_digest(
        {
            "config_sha256": hashlib.sha256(normalized_config_bytes(config_path)).hexdigest(),
            "class_selection_sha256": hashlib.sha256(
                normalized_config_bytes(classes_path)
            ).hexdigest(),
        }
    )


def published_config_fingerprint(config_path: Path, classes_path: Path, stored: str | None) -> str:
    """Validate an immutable legacy identity without rewriting it or ignoring content changes."""
    canonical = config_fingerprint(config_path, classes_path)
    if stored is None or stored == canonical:
        return canonical
    config, classes = normalized_config_bytes(config_path), normalized_config_bytes(classes_path)
    # Historical artifacts hashed raw bytes. Accept only the four explicit LF/CRLF variants.
    for config_crlf, classes_crlf in product((False, True), repeat=2):
        candidate = checkpoint_digest(
            {
                "config_sha256": hashlib.sha256(
                    config.replace(b"\n", b"\r\n") if config_crlf else config
                ).hexdigest(),
                "class_selection_sha256": hashlib.sha256(
                    classes.replace(b"\n", b"\r\n") if classes_crlf else classes
                ).hexdigest(),
            }
        )
        if stored == candidate:
            return stored
    raise ValueError("Published config fingerprint differs from content, not only LF/CRLF")
