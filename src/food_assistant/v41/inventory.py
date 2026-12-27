"""Read official train only. Persist restartable evidence outside the published splits."""

import csv
import hashlib
import json
import re
import struct
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from food_assistant.data_pipeline.atomic import atomic_write_json, resource_lock


def digest(path: Path) -> str:
    """Compute the file integrity evidence for one artifact."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(data: bytes) -> Image.Image:
    """Apply EXIF once and decode RGB before hashing or inference."""
    with Image.open(BytesIO(data)) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def pixel_hash(rgb: Image.Image) -> str:
    """Bind a fixed-width big-endian geometry header to RGB bytes."""
    if rgb.mode != "RGB":
        raise ValueError("Expected RGB")
    return hashlib.sha256(struct.pack(">II", *rgb.size) + rgb.tobytes()).hexdigest()


def official(cfg: dict) -> tuple[list[str], dict[str, str]]:
    """Require matching V3 test sequence and an isolated official train pool."""
    meta = Path(cfg["raw"]) / "meta"
    v3 = Path(cfg["v3"])
    labels = (meta / "classes.txt").read_text().splitlines()
    train = (meta / "train.txt").read_text().splitlines()
    test = (meta / "test.txt").read_text().splitlines()
    if len(set(labels)) != cfg["classes"] or len(labels) != cfg["classes"]:
        raise ValueError("Class contract")
    for pool, key in [(train, "train_per_class"), (test, "test_per_class")]:
        if len(set(pool)) != len(pool) or any(
            not re.fullmatch("[a-z0-9_]+/[0-9]+", i) for i in pool
        ):
            raise ValueError("Invalid official IDs")
        if Counter(i.split("/")[0] for i in pool) != dict.fromkeys(labels, cfg[key]):
            raise ValueError("Incomplete official pool")
    if set(test).intersection(train):
        raise ValueError("Official leakage")
    with (v3 / "test.csv").open() as stream:
        if [(r["image_id"], r["class_key"], r["split"]) for r in csv.DictReader(stream)] != [
            (i, i.split("/")[0], "test") for i in test
        ]:
            raise ValueError("Test drift")
    with (v3 / "dataset_manifest.csv").open() as stream:
        refs = {
            r["image_id"]: r["checksum"] for r in csv.DictReader(stream) if r["split"] != "test"
        }
    if not refs.keys() <= set(train):
        raise ValueError("Train pool mismatch")
    return train, refs


def _inspect(item):
    image_id, path, expected, cfg = item
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if expected and sha != expected:
        raise ValueError(f"Integrity failure {image_id}")
    rgb = canonical(data)
    gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
    return dict(
        image_id=image_id,
        relative_path=f"images/{image_id}.jpg",
        file_hash=sha,
        pixel_hash=pixel_hash(rgb),
        width=rgb.width,
        height=rgb.height,
        brightness=float(gray.mean()),
        contrast=float(gray.std()),
        sharpness=float(cv2.Laplacian(gray, cv2.CV_32F).var()),
        dark=float((gray <= cfg["dark"]).mean()),
        bright=float((gray >= cfg["bright"]).mean()),
        reference="v3" if expected else "unverified",
        quality_status="measured",
    )


def inventory(cfg: dict, limit: int | None = None) -> Path:
    """Checkpoint batches and invalidate the cache on policy or input changes."""
    train, refs = official(cfg)
    raw = Path(cfg["raw"]).resolve()
    paths = [raw / "images" / f"{i}.jpg" for i in train[:limit]]
    if any(not p.resolve().is_relative_to(raw) for p in paths):
        raise ValueError("Source outside raw")
    signature = hashlib.sha256(
        json.dumps(
            [
                cfg,
                limit,
                digest(Path(__file__)),
                refs,
                [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in paths],
            ],
            sort_keys=True,
        ).encode()
    )
    root = Path(cfg["output"]).resolve()
    if not root.is_relative_to(Path("artifacts/reports/v41").resolve()) or root.is_relative_to(raw):
        raise ValueError("Unsafe inventory destination")
    out = root / signature.hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    cv2.setNumThreads(1)
    step = cfg["shard"]
    if step <= 0 or not paths:
        raise ValueError("Empty workload")
    with resource_lock(out), ThreadPoolExecutor(cfg["workers"]) as executor:
        state = out / "state.json"
        done = json.loads(state.read_text())["files"] if state.exists() else {}
        for offset in range(0, len(paths), step):
            shard = out / f"{offset:06}.json"
            if shard.name in done:
                if digest(shard) != done[shard.name]:
                    raise ValueError("Corrupt inventory shard")
                continue
            batch = zip(train[offset : offset + step], paths[offset : offset + step])
            rows = list(executor.map(_inspect, ((i, p, refs.get(i), cfg) for i, p in batch)))
            atomic_write_json(shard, rows)
            done[shard.name] = digest(shard)
            atomic_write_json(
                state,
                dict(
                    files=done,
                    scope="train",
                    count=offset + len(rows),
                    complete=offset + len(rows) == len(paths),
                    sample=limit is not None,
                ),
            )
            print(shard, offset + len(rows), round(time.monotonic() - start, 2), flush=True)
    return out


if __name__ == "__main__":
    print(
        inventory(
            json.loads(Path(sys.argv[1]).read_text()),
            int(sys.argv[2]) if len(sys.argv) > 2 else None,
        )
    )
