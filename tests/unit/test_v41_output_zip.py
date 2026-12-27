"""Protect output extraction against overwrites, corrupt ZIPs and path traversal."""

import importlib.util
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/download_kaggle_output_v41.py"


@pytest.fixture
def downloader():
    """Load the download module without authenticating or calling Kaggle."""
    spec = importlib.util.spec_from_file_location("output_zip", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_extract_preserves_members(downloader, tmp_path):
    """Publish nested files only after validating the complete archive."""
    source = tmp_path / "source.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("visual/run/shard.npz", b"synthetic fixture")
    target = tmp_path / "output"
    downloader.extract_archive(source, target)
    assert (target / "visual/run/shard.npz").read_bytes() == b"synthetic fixture"
    with pytest.raises(FileExistsError):
        downloader.extract_archive(source, target)


def test_extract_rejects_escaping_path(downloader, tmp_path):
    """Do not publish a directory or write outside it if a ZIP member escapes."""
    source = tmp_path / "bad.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("../escaped", "bad")
    with pytest.raises(ValueError, match="Unsafe"):
        downloader.extract_archive(source, tmp_path / "output")
    assert not (tmp_path / "output").exists()
    assert not (tmp_path / "escaped").exists()
