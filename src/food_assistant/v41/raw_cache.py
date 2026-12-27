"""Materialize checksum-bound Train bytes on ephemeral storage without altering source data."""

import hashlib
import json
import re
import shutil
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath

from food_assistant.data_pipeline.atomic import atomic_write_json, resource_lock

META_FILES = ("classes.txt", "train.txt", "test.txt")
BUFFER_BYTES = 1024 * 1024
IMAGE_ID = re.compile(r"[a-z0-9_]+/[0-9]+")


def materialize_train_cache(source_raw, source_archive, target, expected):
    """Copy source bytes once and extract only official Train entries under an atomic cache root.

    The expected mapping binds each Train image ID to its immutable file checksum.
    No Test image entry is opened, decoded or extracted. Metadata retains the Test whitelist.
    An existing cache with the same content fingerprint can be reused by subsequent stages.
    """
    source_raw, source_archive, target = map(Path, (source_raw, source_archive, target))
    train = (source_raw / "meta/train.txt").read_text().splitlines()
    protected = set((source_raw / "meta/test.txt").read_text().splitlines())
    if (
        set(train) != expected.keys()
        or len(set(train)) != len(train)
        or set(train) & protected
        or any(not IMAGE_ID.fullmatch(key) for key in train)
    ):
        raise ValueError("Invalid Train cache membership")
    metadata = {name: (source_raw / "meta" / name).read_bytes() for name in META_FILES}
    fingerprint = hashlib.sha256(
        json.dumps(
            dict(
                images=expected,
                metadata={
                    name: hashlib.sha256(data).hexdigest() for name, data in metadata.items()
                },
            ),
            sort_keys=True,
        ).encode()
    ).hexdigest()
    target.parent.mkdir(parents=True, exist_ok=True)
    with resource_lock(target):
        if target.exists():
            proof = json.loads((target / "raw_cache.json").read_text())
            if proof["fingerprint"] != fingerprint or proof["images"] != len(train):
                raise ValueError("Existing cache is incompatible")
            return target
        started = time.monotonic()
        if shutil.disk_usage(target.parent).free < source_archive.stat().st_size * 2:
            raise RuntimeError("Insufficient space for temporary archive and Train cache")
        with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
            workspace = Path(temporary)
            archive_path = workspace / "source.zip"
            source_hash = hashlib.sha256()
            with source_archive.open("rb") as source, archive_path.open("wb") as output:
                while chunk := source.read(BUFFER_BYTES):
                    output.write(chunk)
                    source_hash.update(chunk)
            copy_seconds = time.monotonic() - started
            staging = workspace / "raw"
            (staging / "meta").mkdir(parents=True)
            for name, data in metadata.items():
                (staging / "meta" / name).write_bytes(data)
            with zipfile.ZipFile(archive_path) as archive:
                members = {}
                for entry in archive.infolist():
                    parts = PurePosixPath(entry.filename).parts
                    if len(parts) < 3 or parts[-3] != "images" or not parts[-1].endswith(".jpg"):
                        continue
                    key = f"{parts[-2]}/{parts[-1][:-4]}"
                    if key not in expected:
                        continue
                    if key in members:
                        raise ValueError("Ambiguous image entries in source archive")
                    members[key] = entry
                if members.keys() != expected.keys():
                    raise ValueError("Source archive lacks required Train images")
                for key in train:
                    destination = staging / "images" / f"{key}.jpg"
                    if not destination.resolve().is_relative_to(staging.resolve()):
                        raise ValueError("Unsafe cache image path")
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    checksum = hashlib.sha256()
                    with archive.open(members[key]) as source, destination.open("wb") as output:
                        while chunk := source.read(BUFFER_BYTES):
                            output.write(chunk)
                            checksum.update(chunk)
                    if checksum.hexdigest() != expected[key]:
                        raise ValueError("Cached image differs from immutable inventory")
            atomic_write_json(
                staging / "raw_cache.json",
                dict(
                    fingerprint=fingerprint,
                    images=len(train),
                    test_images_extracted=0,
                    archive_sha256=source_hash.hexdigest(),
                    archive_source=str(source_archive),
                    copy_seconds=copy_seconds,
                    total_seconds=time.monotonic() - started,
                    policy="byte-preserving ephemeral Train-only cache",
                ),
            )
            staging.rename(target)
    return target
