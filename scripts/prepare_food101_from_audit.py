"""Reuse audited hashes; preserve official test and group development images without leakage."""

import argparse
import csv
import random
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from audit_food101 import ROOT, csv_write, sha, training_lock, validation_selection

from food_assistant.ml.datasets import FIELDS, read_json, write_json


def write_manifest(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def validate_splits(rows, official_test):
    paths, ids, hashes, classes = set(), set(), defaultdict(set), defaultdict(Counter)
    for row in rows:
        assert row["relative_path"] not in paths, "Repeated path"
        assert row["image_id"] not in ids, "Repeated image ID"
        paths.add(row["relative_path"])
        ids.add(row["image_id"])
        hashes[row["checksum"]].add(row["split"])
        classes[row["class_key"]][row["split"]] += 1
    assert all(len(splits) == 1 for splits in hashes.values()), "Cross-split SHA leakage"
    assert {r["image_id"] for r in rows if r["split"] == "test"} == official_test
    assert len(classes) == 101
    assert all(
        counts["test"] == 250 and counts["train"] and counts["val"] for counts in classes.values()
    )
    return classes


def prepare(audit_dir, destination, report_dir, seed=42):
    if destination.exists() or report_dir.exists():
        raise FileExistsError(
            "Use new output directories; existing manifests/reports are immutable"
        )
    summary = read_json(audit_dir / "summary.json")
    assert summary["total_files"] == summary["valid_images"] == 101000
    assert summary["error_images"] == summary["missing_images"] == 0
    assert not summary["metadata_errors"]
    root = Path(summary["root"]).resolve()
    assert root == (ROOT / "data/raw/food-101").resolve()
    source_hashes = {p.name: sha(p) for p in audit_dir.glob("*") if p.is_file()}
    with (audit_dir / "image_inventory.csv").open(encoding="utf-8-sig", newline="") as handle:
        inventory = list(csv.DictReader(handle))
    assert len(inventory) == 101000 and not any(r["errors"] for r in inventory)
    assert len({r["relative_path"] for r in inventory}) == len(inventory)
    assert len({r["image_id"] for r in inventory}) == len(inventory)
    classes = (root / "meta/classes.txt").read_text(encoding="utf-8").splitlines()
    assert len(classes) == len(set(classes)) == 101
    official = {
        split: set((root / f"meta/{split}.txt").read_text().splitlines())
        for split in ("train", "test")
    }
    assert len(official["test"]) == 25250 and len(official["train"]) == 75750
    assert not official["test"] & official["train"]
    for split in official:
        assert {r["image_id"] for r in inventory if r["official_split"] == split} == official[split]
    groups, checked = defaultdict(list), set()
    audit_time = datetime.fromisoformat(summary["created_at"]).timestamp()
    for i, row in enumerate(inventory):
        assert len(row["checksum"]) == 64 and all(c in "0123456789abcdef" for c in row["checksum"])
        assert row["relative_path"] == f"images/{row['image_id']}.jpg"
        assert PurePosixPath(row["image_id"]).parts[0] == row["class_key"] in classes
        path = root / row["relative_path"]
        assert path.resolve().is_relative_to(root), "Unsafe path"
        stat = path.stat()  # Existence/freshness only; no full dataset pixel decoding or rehash.
        if stat.st_mtime > audit_time:
            assert sha(path) == row["checksum"], (
                f"Image changed after audit: {row['relative_path']}"
            )
            checked.add(row["relative_path"])
        groups[row["checksum"]].append(row)
        if (i + 1) % 25000 == 0:
            print(f"Verified cached inventory metadata/existence: {i + 1}/101000", flush=True)
    assert len(groups) == summary["unique_sha256"]
    duplicates = [group for group in groups.values() if len(group) > 1]
    assert len(duplicates) == summary["duplicate_groups"]
    # Necessary small content checks: every duplicate member and one image per class.
    spot_checks = {r["relative_path"]: r for group in duplicates for r in group}
    for key in classes:
        row = next(r for r in inventory if r["class_key"] == key)
        spot_checks[row["relative_path"]] = row
    for relative, row in spot_checks.items():
        assert sha(root / relative) == row["checksum"], f"Audit checksum stale: {relative}"
        checked.add(relative)
    test_hashes = {r["checksum"] for r in inventory if r["official_split"] == "test"}
    excluded = [
        {**row, "exclusion_reason": "development_SHA256_matches_official_test"}
        for row in inventory
        if row["official_split"] == "train" and row["checksum"] in test_hashes
    ]
    excluded_paths = {r["relative_path"] for r in excluded}
    retained = [row for row in inventory if row["relative_path"] not in excluded_paths]
    development_groups = [group for digest, group in groups.items() if digest not in test_hashes]
    conflicts = [group for group in development_groups if len({r["class_key"] for r in group}) > 1]
    conflict_hashes = {group[0]["checksum"] for group in conflicts}
    rng, validation_paths = random.Random(seed), set()
    for key in classes:
        eligible = [
            group
            for group in development_groups
            if group[0]["class_key"] == key and group[0]["checksum"] not in conflict_hashes
        ]
        available = sum(r["class_key"] == key and r["official_split"] == "train" for r in retained)
        target = round(available * 0.2)
        # Grouped subset sum gives the nearest possible per-class 20% without breaking SHA groups.
        for quota in sorted(range(available + 1), key=lambda q: (abs(q - target), q)):
            try:
                selected = validation_selection(eligible, quota, rng)
                break
            except ValueError:
                continue
        validation_paths.update(selected)
    mapping = {key: index for index, key in enumerate(classes)}
    records = [
        {
            "image_id": r["image_id"],
            "relative_path": r["relative_path"],
            "source_dataset": "food101",
            "class_id": mapping[r["class_key"]],
            "class_key": r["class_key"],
            "split": "test"
            if r["official_split"] == "test"
            else "val"
            if r["relative_path"] in validation_paths
            else "train",
            "checksum": r["checksum"],
            "validation_status": "valid",
            "dataset_version": destination.name,
            "capture_group": "",
        }
        for r in retained
    ]
    counts = validate_splits(records, official["test"])
    assert len(records) + len(excluded) == len(inventory)
    assert not excluded_paths & {r["relative_path"] for r in records}
    assert all(r["split"] == "train" for r in records if r["checksum"] in conflict_hashes)
    assert all(
        abs(counts[key]["val"] / (counts[key]["train"] + counts[key]["val"]) - 0.2) < 0.01
        for key in classes
    )
    destination.mkdir(parents=True, exist_ok=False)
    report_dir.mkdir(parents=True, exist_ok=False)
    for name, rows in [("dataset_manifest", records)] + [
        (split, [r for r in records if r["split"] == split]) for split in ("train", "val", "test")
    ]:
        write_manifest(destination / f"{name}.csv", rows)
    write_json(
        destination / "labels.json",
        {
            "schema_version": "1.0",
            "dataset_version": destination.name,
            "labels": [
                {
                    "class_id": i,
                    "class_key": key,
                    "display_name_vi": key,
                    "display_name_en": key.replace("_", " "),
                }
                for key, i in mapping.items()
            ],
        },
    )
    per_class = [
        {
            "class_key": key,
            "class_id": mapping[key],
            **counts[key],
            "excluded": sum(r["class_key"] == key for r in excluded),
            "validation_fraction": counts[key]["val"] / (counts[key]["train"] + counts[key]["val"]),
        }
        for key in classes
    ]
    csv_write(
        report_dir / "per_class.csv",
        per_class,
        ["class_key", "class_id", "train", "val", "test", "excluded", "validation_fraction"],
    )
    csv_write(
        report_dir / "excluded_images.csv",
        excluded,
        [
            "image_id",
            "relative_path",
            "class_key",
            "official_split",
            "checksum",
            "exclusion_reason",
        ],
    )
    write_json(report_dir / "excluded_images.json", {"images": excluded})
    csv_write(
        report_dir / "duplicate_assignments.csv",
        [
            {
                "checksum": r["checksum"],
                "relative_path": r["relative_path"],
                "class_key": r["class_key"],
                "split": r["split"],
                "conflicting_labels": r["checksum"] in conflict_hashes,
            }
            for r in records
            if len(groups[r["checksum"]]) > 1
        ],
        ["checksum", "relative_path", "class_key", "split", "conflicting_labels"],
    )
    result = {
        "dataset_version": destination.name,
        "root": str(root),
        "seed": seed,
        "prepared_at": datetime.now(UTC).isoformat(),
        "image_count": len(records),
        "class_count": len(classes),
        "split_counts": dict(Counter(r["split"] for r in records)),
        "excluded_images": len(excluded),
        "official_test_preserved": True,
        "duplicate_paths": 0,
        "cross_split_SHA256_groups": 0,
        "remaining_duplicate_groups": len(duplicates)
        - summary["official_train_test_duplicate_groups"],
        "conflicting_label_groups_retained_in_train": len(conflicts),
        "warning": (
            "Identical content has different source labels in two train-only groups; "
            "no relabeling performed"
        ),
        "audit_reused": str(audit_dir),
        "source_audit_checksums": source_hashes,
        "raw_pixels_rescanned": 0,
        "raw_checksums_rechecked": len(checked),
        "existence_and_mtime_checked": len(inventory),
        "full_SHA_verification_basis": "cached inventory from complete audit",
        "validation_fraction": 0.2,
        "method": (
            "seeded SHA-grouped class-stratified development split; exclude train/test matches"
        ),
        "source": "Food-101 official ETH release",
        "ready_for_training_101": True,
        "readiness": "READY_WITH_LABEL_QUALITY_WARNINGS",
        "report_dir": str(report_dir),
    }
    write_json(destination / "dataset_metadata.json", result)
    write_json(destination / "quality_report.json", result)
    write_json(report_dir / "summary.json", result)
    files = [p for p in destination.iterdir() if p.is_file()] + [
        p for p in report_dir.iterdir() if p.is_file()
    ]
    write_json(report_dir / "checksums.json", {str(p.relative_to(ROOT)): sha(p) for p in files})
    # Reload published CSV to verify the deliverable, not only in-memory records.
    with (destination / "dataset_manifest.csv").open(encoding="utf-8", newline="") as handle:
        published = list(csv.DictReader(handle))
    validate_splits(published, official["test"])
    assert len(published) == len(records)
    assert all(sha(audit_dir / name) == value for name, value in source_hashes.items())
    print(
        {
            "splits": result["split_counts"],
            "excluded": len(excluded),
            "ready": result["readiness"],
            "manifest": str(destination),
            "report": str(report_dir),
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "data/splits/food101-101-v2")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    assert args.output.resolve().is_relative_to((ROOT / "data/splits").resolve())
    protected = [p for p in (ROOT / "data/splits/v1").rglob("*") if p.is_file()]
    protected += [ROOT / "artifacts/production/current.json"]
    protected += [p for p in (ROOT / "artifacts/models").rglob("*") if p.is_file()]
    before = {p: sha(p) for p in protected}
    report = (
        ROOT
        / "artifacts/reports/food101_audit"
        / datetime.now(UTC).strftime("preparation_%Y%m%dT%H%M%S_%fZ")
    )
    with training_lock("food101_full_prepare", report.parent, check_processes=False):
        prepare(args.audit.resolve(), args.output.resolve(), report, args.seed)
    assert all(sha(path) == checksum for path, checksum in before.items()), "Protected file changed"
    print("PASS: POC/checkpoints/production hashes unchanged; no training or image modification")


if __name__ == "__main__":
    main()
