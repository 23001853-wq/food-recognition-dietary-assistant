"""Download authenticated notebook output as one archive and publish it atomically."""

import argparse
import hashlib
import json
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path

from food_assistant.data_pipeline.atomic import atomic_write_json

BUFFER_BYTES = 1024 * 1024


def extract_archive(archive, target):
    """Reject unsafe ZIP members and incomplete archives before publishing a new directory."""
    target = Path(target)
    if target.exists():
        raise FileExistsError("Existing output is preserved")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        staging = Path(temporary) / "output"
        staging.mkdir()
        with zipfile.ZipFile(archive) as source:
            for member in source.infolist():
                if not (staging / member.filename).resolve().is_relative_to(
                    staging.resolve()
                ) or stat.S_ISLNK(member.external_attr >> 16):
                    raise ValueError("Unsafe output member")
            required = sum(member.file_size for member in source.infolist())
            if shutil.disk_usage(target.parent).free < required:
                raise RuntimeError("Insufficient space to extract output")
            if source.testzip() is not None:
                raise ValueError("Output archive failed CRC")
            source.extractall(staging)
        staging.rename(target)
    return target


def download_output(resource, target):
    """Stream a version-specific ZIP using Kaggle SDK authentication without exposing tokens."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest

    owner, slug, version = resource.split("/")
    target = Path(target)
    if target.exists():
        raise FileExistsError("Existing output is preserved")
    target.parent.mkdir(parents=True, exist_ok=True)
    archive = target.with_suffix(".zip")
    metadata = target.with_suffix(".download.json")
    if not archive.exists():
        request = ApiDownloadKernelOutputRequest()
        request.owner_slug, request.kernel_slug, request.version_number = owner, slug, int(version)
        api = KaggleApi()
        api.authenticate()
        pending = archive.with_suffix(".part")
        checksum = hashlib.sha256()
        with api.build_kaggle_client() as client:
            with client.kernels.kernels_api_client.download_kernel_output(request) as response:
                response.raise_for_status()
                with pending.open("wb") as stream:
                    for chunk in response.iter_content(BUFFER_BYTES):
                        if chunk:
                            stream.write(chunk)
                            checksum.update(chunk)
        with zipfile.ZipFile(pending) as source:
            if source.testzip() is not None:
                raise ValueError("Downloaded ZIP failed CRC")
        pending.rename(archive)
        atomic_write_json(
            metadata,
            dict(resource=resource, sha256=checksum.hexdigest(), bytes=archive.stat().st_size),
        )
    proof = json.loads(metadata.read_text())
    with archive.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    if proof["resource"] != resource or checksum != proof["sha256"]:
        raise ValueError("Output archive identity mismatch")
    return extract_archive(archive, target)


def main():
    """Download the requested notebook version while preserving prior output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resource")
    parser.add_argument("target", type=Path)
    options = parser.parse_args()
    print(download_output(options.resource, options.target))


if __name__ == "__main__":
    main()
