"""Bounded, resumable HOG extraction for a pinned Food-101 manifest."""

import csv
import hashlib
import json
import os
from collections import Counter
from importlib.metadata import version
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import psutil
from PIL import Image, ImageOps
from sklearn.preprocessing import StandardScaler

from food_assistant.ml import hog_features


def load_hog_splits(directory, raw_root, config, smoke=False):
    """Load train/validation rows and check the entire table without opening test images."""
    directory, root = Path(directory), Path(raw_root).resolve(strict=True)
    files = {}
    for name, key in (("dataset_manifest.csv", "manifest"), ("labels.json", "labels")):
        data = (directory / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != config[f"expected_{key}_sha256"]:
            raise ValueError(f"Unexpected {name} checksum")
        files[key] = data
    labels = json.loads(files["labels"])
    class_count = config["expected_num_classes"]
    mapping = {item["class_key"]: item["class_id"] for item in labels["labels"]}
    if (
        labels["dataset_version"] != config["expected_dataset_version"]
        or list(mapping.values()) != list(range(class_count))
        or len(labels["labels"]) != class_count
    ):
        raise ValueError("Unexpected frozen class mapping")
    rows = {"train": [], "val": []}
    counts, sampled = Counter(), Counter()
    for row in csv.DictReader(files["manifest"].decode("utf-8-sig").splitlines()):
        split, label = row["split"], row["class_key"]
        if (
            label not in mapping
            or int(row["class_id"]) != mapping[label]
            or row["dataset_version"] != labels["dataset_version"]
            or row["validation_status"] != "valid"
        ):
            raise ValueError(f"Invalid manifest row: {row['image_id']}")
        counts[split] += 1
        if split in rows and (not smoke or sampled[split, label] < 2):
            rows[split].append(row)
            sampled[split, label] += 1
    if counts != config["expected_split_counts"]:
        raise ValueError(f"Unexpected split counts: {counts}")
    return root, labels, rows


def feature_chunks(cache_root, raw_root, split, rows, config):
    """Yield float32 chunks, publishing each complete chunk in one atomic rename."""
    block_size = config["hog_cache_chunk"]
    if block_size < 1:
        raise ValueError("hog_cache_chunk must be positive")
    width, height = config["image_size"]
    cell_h, cell_w = config["hog"]["pixels_per_cell"]
    block_h, block_w = config["hog"]["cells_per_block"]
    dimensions = (
        (height // cell_h - block_h + 1)
        * (width // cell_w - block_w + 1)
        * block_h
        * block_w
        * config["hog"]["orientations"]
    )
    if dimensions < 1:
        raise ValueError("HOG feature dimensions must be positive")
    identity = {
        "root": str(raw_root),
        "rows": [(row["relative_path"], row["checksum"]) for row in rows],
        "image_size": config["image_size"],
        "hog": config["hog"],
        "chunk": block_size,
        "extractor": hashlib.sha256(Path(hog_features.__file__).read_bytes()).hexdigest(),
        "cache_code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "versions": [cv2.__version__, np.__version__, version("pillow"), version("scikit-image")],
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    folder = Path(cache_root) / split / key
    folder.mkdir(parents=True, exist_ok=True)
    print(f"HOG {split}: {len(rows)} images, {dimensions} features, cache {folder}", flush=True)
    for start in range(0, len(rows), block_size):
        chunk = rows[start : start + block_size]
        path = folder / f"{start:08d}.npz"
        shape = (len(chunk), dimensions)
        if path.is_file():
            with np.load(path, allow_pickle=False) as saved:
                features = saved["features"]
            if features.shape != shape or features.dtype != np.float32:
                raise ValueError(f"Invalid HOG cache chunk: {path}")
            action = "cache hit"
        else:
            features = np.empty(shape, dtype=np.float32)
            for index, row in enumerate(chunk):
                image_path = (raw_root / row["relative_path"]).resolve()
                if not image_path.is_relative_to(raw_root):
                    raise ValueError(f"Image outside raw root: {row['relative_path']}")
                data = image_path.read_bytes()
                if hashlib.sha256(data).hexdigest() != row["checksum"]:
                    raise ValueError(f"Raw checksum mismatch: {row['relative_path']}")
                with Image.open(BytesIO(data)) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                    features[index] = hog_features.extract_hog(image, config)
            if not np.isfinite(features).all():
                raise ValueError(f"Non-finite HOG features in {split}, offset {start}")
            pending = path.with_suffix(".pending")
            with pending.open("wb") as stream:
                np.savez(stream, features=features)
                stream.flush()
                os.fsync(stream.fileno())
            pending.replace(path)
            action = "cached new features"
        if not np.isfinite(features).all():
            raise ValueError(f"Non-finite HOG cache chunk: {path}")
        print(f"HOG {split}: {start + len(chunk)}/{len(rows)} ({action})", flush=True)
        yield features


class CachedHogSplit:
    """Small dataset contract for export, backed by independent feature chunks."""

    def __init__(self, labels, raw_root, rows, split, config, cache_root):
        self.labels = labels
        self.metadata = {"root": str(raw_root), "source": "Food-101"}
        self.rows = rows
        self.raw_root = raw_root
        self.split = split
        self.config = config
        self.cache_root = cache_root

    def __len__(self):
        return len(self.rows)

    def chunks(self):
        return feature_chunks(self.cache_root, self.raw_root, self.split, self.rows, self.config)

    def targets(self):
        return np.asarray([int(row["class_id"]) for row in self.rows], dtype=np.int32)


def materialize_chunks(chunks, count, dtype):
    """Allocate the destination once, without concatenation or a full-size intermediate."""
    filled = 0
    output = None
    for chunk in chunks:
        if output is None:
            output = np.empty((count, chunk.shape[1]), dtype=dtype)
        output[filled : filled + len(chunk)] = chunk
        filled += len(chunk)
    if output is None or filled != count:
        raise ValueError("HOG cache row count mismatch")
    return output


def prepare_cached_fit(train, val, config):
    """Fit scaling in bounded blocks and keep one contiguous float64 training matrix."""
    cv2.setNumThreads(1)
    val_x = materialize_chunks(val.chunks(), len(val), np.float32)
    # Finish extraction on disk before reserving the training matrix or liblinear memory.
    for _ in train.chunks():
        pass
    available = psutil.virtual_memory().available / 2**30
    minimum = config["min_available_ram_gib"]
    if len(train) > 1000 and available < minimum:
        raise RuntimeError(
            f"HOG fit needs at least {minimum} GiB available RAM ({available:.1f} GiB now). "
            "Close heavy apps and retry with a new run ID. The feature cache is ready."
        )
    print(f"HOG scaling train features in blocks, RAM available {available:.1f} GiB", flush=True)
    train_x = materialize_chunks(train.chunks(), len(train), np.float64)
    scaler = StandardScaler()
    batch = 1024
    for start in range(0, len(train_x), batch):
        scaler.partial_fit(train_x[start : start + batch])
    for start in range(0, len(train_x), batch):
        scaler.transform(train_x[start : start + batch], copy=False)
    return train_x, val_x, scaler
