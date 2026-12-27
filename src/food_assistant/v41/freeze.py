"""Publish an immutable dataset snapshot with explicit cleaning coverage."""

import csv
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from food_assistant.data_pipeline.atomic import atomic_write_csv, atomic_write_json, resource_lock
from food_assistant.v41.inventory import digest, official
from food_assistant.v41.manifest import audit

SPLITS = ("train", "val", "test")
README = """# Food-101 V4.1 dataset release

This immutable snapshot preserves the existing split assignments and official Test.
It applies exact RGB-pixel deduplication, quarantines cross-label pixel conflicts,
and excludes known file-checksum overlaps from the Train side of official Test.

Release status FROZEN_RELEASE refers to dataset versioning. Full-dataset SSCD and
CLIP cleaning, threshold calibration and independent duplicate review are incomplete.
The source decisions remain AI_REVIEWED_PROVISIONAL. No HUMAN_VERIFIED evidence is claimed.
This release does not certify completion of the V4.1 research protocol or permit
bypassing the existing formal-training gates. Ground-truth segmentation is unavailable.

Images are referenced relative to data/raw/food-101 and are not copied or modified.
test.csv is an exact byte copy of v3/test.csv. All JSON Test records are unchanged.
See evidence.json, leakage_audit.json, exclusions.json and checksums.json.
Use SHA-256 for integrity only. No thresholds were tuned on Test.
"""


def check_snapshot(rows, test, inventory, exclusions, labels, development_ids):
    """Audit coverage, mapping and known leakage against immutable inventory metadata."""
    result = audit(rows, test)
    selected = [row for row in rows if row["split"] != "test"]
    ids = {row["image_id"] for row in selected}
    removed = [row["image_id"] for row in exclusions]
    if len(set(removed)) != len(removed) or ids & set(removed):
        raise ValueError("Overlapping exclusion decisions")
    if ids | set(removed) != inventory.keys():
        raise ValueError("Incomplete official Train accounting")
    protected = {row["checksum"] for row in test}
    pixel_labels = defaultdict(set)
    for key, origin in inventory.items():
        pixel_labels[origin["pixel_hash"]].add(key.split("/")[0])
    for decision in exclusions:
        key = decision["image_id"]
        origin = inventory[key]
        reason = decision["reason"]
        if reason == "official_test_checksum_overlap":
            if origin["file_hash"] not in protected:
                raise ValueError("Unproven Test overlap exclusion")
        elif reason == "exact_pixel_same_label_duplicate":
            representative = decision.get("representative")
            if (
                representative not in ids
                or inventory[representative]["pixel_hash"] != origin["pixel_hash"]
                or representative.split("/")[0] != key.split("/")[0]
            ):
                raise ValueError("Unproven duplicate exclusion")
        elif reason == "exact_pixel_cross_label_requires_label_review":
            if len(pixel_labels[origin["pixel_hash"]]) < 2:
                raise ValueError("Unproven label conflict")
        else:
            raise ValueError("Unknown exclusion reason")
    pixels = set()
    for row in selected:
        key = row["image_id"]
        origin = inventory[key]
        if any(
            row[a] != origin[b]
            for a, b in (
                ("checksum", "file_hash"),
                ("pixel_hash", "pixel_hash"),
                ("relative_path", "relative_path"),
            )
        ):
            raise ValueError("Inventory identity drift")
        if row["relative_path"] != f"images/{key}.jpg":
            raise ValueError("Invalid image path")
        if not 0 <= int(row["class_id"]) < len(labels):
            raise ValueError("Invalid class ID")
        if (
            labels[int(row["class_id"])] != row["class_key"]
            or key.split("/")[0] != row["class_key"]
        ):
            raise ValueError("Class mapping drift")
        if row["checksum"] in protected:
            raise ValueError("Known official Test overlap")
        if row["pixel_hash"] in pixels:
            raise ValueError("Repeated retained pixels")
        pixels.add(row["pixel_hash"])
        if key in development_ids and row["split"] == "val":
            raise ValueError("Development ID in Validation")
    for split in SPLITS:
        if {row["class_key"] for row in rows if row["split"] == split} != set(labels):
            raise ValueError("Incomplete class coverage")
    result.update(
        known_file_overlap=0,
        retained_pixel_duplicates=0,
        excluded=len(removed),
        development_validation_overlap=0,
        official_test_unchanged=True,
        cross_test_pixel_audit="NOT_RUN",
        near_duplicate_audit="INCOMPLETE",
        evidence="cached full Train inventory and official metadata; no image rehash",
    )
    return result


def publish(config, local):
    """Validate cached evidence then atomically publish a new version without resplitting."""
    target, source = Path(config["target"]), Path(config["source"])
    if target.exists():
        raise FileExistsError("Published releases are immutable")
    proof = json.loads((source / "evidence.json").read_text())
    if digest(source / "manifest.json") != proof["manifest_sha256"]:
        raise ValueError("Source manifest changed")
    train, refs = official(local)
    folder = Path(config["inventory"])
    state = json.loads((folder / "state.json").read_text())
    if state["sample"] or not state["complete"] or state["scope"] != "train":
        raise ValueError("Incomplete inventory")
    inventory = {}
    for name, expected in state["files"].items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()) or digest(path) != expected:
            raise ValueError("Inventory integrity failure")
        for row in json.loads(path.read_text()):
            if row["image_id"] in inventory:
                raise ValueError("Repeated inventory ID")
            inventory[row["image_id"]] = row
    if inventory.keys() != set(train):
        raise ValueError("Official Train inventory mismatch")
    if any(inventory[key]["file_hash"] != expected for key, expected in refs.items()):
        raise ValueError("V3 inventory checksum mismatch")
    rows = json.loads((source / "manifest.json").read_text())
    exclusions = json.loads((source / "exclusions.json").read_text())
    if any(row["reason"] not in config["allowed_exclusions"] for row in exclusions):
        raise ValueError("Unexpected exclusion policy")
    with (Path(local["v3"]) / "test.csv").open(newline="") as stream:
        test = list(csv.DictReader(stream))
    labels = (Path(local["raw"]) / "meta/classes.txt").read_text().splitlines()
    result = check_snapshot(
        rows, test, inventory, exclusions, labels, set(proof["development_ids"])
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with resource_lock(target), tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        staging = Path(temporary) / target.name
        staging.mkdir()
        shutil.copyfile(source / "manifest.json", staging / "manifest.json")
        shutil.copyfile(source / "exclusions.json", staging / "exclusions.json")
        shutil.copyfile(Path(local["v3"]) / "test.csv", staging / "test.csv")
        for split in SPLITS:
            partition = [row for row in rows if row["split"] == split]
            if split != "test":
                atomic_write_csv(staging / f"{split}.csv", partition, sorted(partition[0]))
        fields = sorted(set().union(*(row.keys() for row in rows)))
        atomic_write_csv(staging / "dataset_manifest.csv", rows, fields)
        atomic_write_json(staging / "class_mapping.json", dict(enumerate(labels)))
        atomic_write_json(staging / "leakage_audit.json", result)
        atomic_write_json(
            staging / "class_distribution.json",
            {
                split: dict(Counter(row["class_key"] for row in rows if row["split"] == split))
                for split in SPLITS
            },
        )
        atomic_write_json(
            staging / "evidence.json",
            {
                "version": config["version"],
                "status": "FROZEN_RELEASE",
                "created_at": datetime.now(UTC).isoformat(),
                "human_verified": False,
                "research_protocol_complete": False,
                "formal_training_eligible": False,
                "review_status": "AUTOMATED_EXACT_PIXEL_POLICY",
                "sscd_full_dataset": "NOT_RUN",
                "clip_full_dataset": "NOT_RUN",
                "source": str(source),
                "source_sha256": proof["manifest_sha256"],
                "manifest_sha256": digest(staging / "manifest.json"),
                "source_evidence_sha256": digest(source / "evidence.json"),
                "inventory_state_sha256": digest(folder / "state.json"),
                "publisher_sha256": digest(Path(__file__)),
                "config": config,
                "test_csv_sha256": digest(staging / "test.csv"),
                "counts": result["counts"],
                "excluded": len(exclusions),
                "seed": proof["seed"],
                "split_reused": True,
            },
        )
        (staging / "README.md").write_text(README, encoding="utf8")
        atomic_write_json(
            staging / "checksums.json",
            {path.name: digest(path) for path in staging.iterdir() if path.is_file()},
        )
        if target.exists():
            raise FileExistsError("Concurrent publication")
        staging.rename(target)
    return target
