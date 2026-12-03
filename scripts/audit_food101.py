"""Read-only full Food-101 audit and strictly leakage-free versioned manifest preparation."""

import argparse
import csv
import hashlib
import io
import json
import random
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from PIL import Image

from food_assistant.ml.datasets import FIELDS, audit_manifest, write_json
from food_assistant.utils.process_lock import training_lock

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def csv_write(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def inspect_image(path, root, membership, classes):
    relative = path.relative_to(root).as_posix()
    parts = path.relative_to(root / "images").parts
    image_id = "/".join(parts[:-1] + (path.stem,))
    row = {
        "relative_path": relative,
        "image_id": image_id,
        "class_key": parts[0],
        "official_split": membership.get(image_id, "unknown"),
        "width": "",
        "height": "",
        "format": "",
        "mode": "",
        "checksum": "",
        "errors": [],
        "warnings": [],
    }
    if len(parts) != 2 or parts[0] not in classes or image_id not in membership:
        row["errors"].append("unexpected_path_or_label")
    if path.suffix.lower() != ".jpg":
        row["errors"].append("unexpected_extension")
    try:
        original = path.stat()
        data = path.read_bytes()
        row["checksum"] = hashlib.sha256(data).hexdigest()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with Image.open(io.BytesIO(data)) as image:
                row.update(
                    width=image.width, height=image.height, format=image.format, mode=image.mode
                )
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                image.load()  # JPEG verify alone does not detect every truncated scan.
            row["warnings"].extend(type(w.message).__name__ for w in caught)
        if row["format"] != "JPEG":
            row["errors"].append("decoded_format_not_JPEG")
        width, height = row["width"], row["height"]
        if (
            min(width, height) < 32
            or max(width, height) > 512
            or max(width, height) / min(width, height) > 5
        ):
            row["warnings"].append("unusual_dimensions")
        if row["mode"] != "RGB":
            row["warnings"].append("non_RGB_convertible_by_existing_pipeline")
        after = path.stat()
        if (original.st_size, original.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            row["errors"].append("file_changed_during_audit")
    except Exception as exc:
        row["errors"].append(f"decode_or_read_error:{type(exc).__name__}:{exc}")
    return row


def validation_selection(groups, target, rng):
    """Subset-sum groups without splitting a SHA group; exact quota or explicit failure."""
    groups = list(groups)
    rng.shuffle(groups)
    choices = {0: []}
    for group in groups:
        size = len(group)
        for count, selection in sorted(list(choices.items()), reverse=True):
            total = count + size
            if total <= target and total not in choices:
                choices[total] = selection + [group]
        if target in choices:
            return {r["relative_path"] for group in choices[target] for r in group}
    raise ValueError(f"Cannot meet validation quota {target} without splitting duplicates")


def create_manifest(rows, classes, root, destination, report_dir, seed):
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing manifest directory: {destination}")
    by_hash = defaultdict(list)
    for row in rows:
        by_hash[row["checksum"]].append(row)
    val_paths, rng = set(), random.Random(seed)
    for key in classes:
        # Cross-label groups stay in train. Never silently relabel any original image.
        eligible = [
            group
            for group in by_hash.values()
            if group[0]["official_split"] == "train" and {r["class_key"] for r in group} == {key}
        ]
        val_paths.update(validation_selection(eligible, 150, rng))
    version = "food101-101-v1"
    mapping = {key: index for index, key in enumerate(classes)}
    records = [
        {
            "image_id": row["image_id"],
            "relative_path": row["relative_path"],
            "source_dataset": "food101",
            "class_id": mapping[row["class_key"]],
            "class_key": row["class_key"],
            "split": "test"
            if row["official_split"] == "test"
            else "val"
            if row["relative_path"] in val_paths
            else "train",
            "checksum": row["checksum"],
            "validation_status": "valid",
            "dataset_version": version,
            "capture_group": "",
        }
        for row in rows
    ]
    print(
        "Reusing audit_manifest to verify all paths, hashes and cross-split duplication", flush=True
    )
    stats = audit_manifest(records, root)
    assert stats["split_counts"] == {"train": 60600, "val": 15150, "test": 25250}
    for key in classes:
        counts = Counter(r["split"] for r in records if r["class_key"] == key)
        assert counts == {"train": 600, "val": 150, "test": 250}
    assert {r["image_id"] for r in records if r["split"] == "test"} == {
        r["image_id"] for r in rows if r["official_split"] == "test"
    }
    destination.mkdir(parents=True, exist_ok=False)
    for name, subset in [("dataset_manifest", records)] + [
        (split, [r for r in records if r["split"] == split]) for split in ("train", "val", "test")
    ]:
        # Existing training reader expects a non-BOM header.
        with (destination / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(subset)
    write_json(
        destination / "labels.json",
        {
            "schema_version": "1.0",
            "dataset_version": version,
            "labels": [
                {
                    "class_id": mapping[key],
                    "class_key": key,
                    "display_name_en": key.replace("_", " "),
                    "display_name_vi": key,
                }
                for key in classes
            ],
        },
    )
    write_json(
        destination / "dataset_metadata.json",
        {
            **stats,
            "dataset_version": version,
            "root": str(root),
            "seed": seed,
            "validation_fraction": 0.2,
            "method": "SHA-grouped original train, 600/150 per class; official test unchanged",
            "prepared_at": datetime.now(UTC).isoformat(),
            "source": "Food-101 official ETH release",
            "audit_report": str(report_dir),
            "official_test_preserved": True,
        },
    )
    write_json(destination / "quality_report.json", stats)
    return stats["split_counts"]


def audit(root, report_dir, destination, workers=4, seed=42):
    root = root.resolve()
    report_dir.mkdir(parents=True, exist_ok=False)
    classes = (root / "meta/classes.txt").read_text(encoding="utf-8").splitlines()
    metadata_errors, membership = [], {}
    expected_counts = {"train": 750, "test": 250}
    if len(classes) != 101 or len(set(classes)) != 101:
        metadata_errors.append("classes.txt must contain 101 unique labels")
    for split in ("train", "test"):
        names = (root / f"meta/{split}.txt").read_text(encoding="utf-8").splitlines()
        counts = Counter()
        for name in names:
            parts = PurePosixPath(name).parts
            if len(parts) != 2 or parts[0] not in classes or not parts[1].isdigit():
                metadata_errors.append(f"Invalid metadata label/path:{split}:{name}")
                continue
            counts[parts[0]] += 1
            if name in membership:
                metadata_errors.append(f"Duplicate or overlapping official path:{name}")
            membership[name] = split
        if any(counts[key] != expected_counts[split] for key in classes):
            metadata_errors.append(f"Incorrect per-class official {split} counts")
        json_data = json.loads((root / f"meta/{split}.json").read_text(encoding="utf-8"))
        json_names = [name for key, entries in json_data.items() for name in entries]
        if set(json_data) != set(classes) or Counter(json_names) != Counter(names):
            metadata_errors.append(f"Official {split}.json disagrees with .txt labels/paths")
        if any(
            name.split("/")[0] != key
            for key, names_in_class in json_data.items()
            for name in names_in_class
        ):
            metadata_errors.append(f"Official {split}.json contains wrong class assignments")
    files = sorted(p for p in (root / "images").rglob("*") if p.is_file())
    print(
        f"Auditing {len(files)} physical files, workers={workers}; original files read-only",
        flush=True,
    )
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for offset in range(0, len(files), 1000):
            batch = files[offset : offset + 1000]
            rows.extend(executor.map(lambda p: inspect_image(p, root, membership, classes), batch))
            print(f"Decoded and SHA-256 checked {len(rows)}/{len(files)}", flush=True)
    actual_ids = {row["image_id"] for row in rows}
    missing = sorted(set(membership) - actual_ids)
    if len(files) != 101000:
        metadata_errors.append(f"Expected 101000 physical files, got {len(files)}")
    if missing:
        metadata_errors.append(f"Missing {len(missing)} officially listed images")
    groups = defaultdict(list)
    for row in rows:
        if row["checksum"]:
            groups[row["checksum"]].append(row)
    duplicates = [
        {
            "checksum": checksum,
            "file_count": len(group),
            "official_splits": sorted({r["official_split"] for r in group}),
            "class_keys": sorted({r["class_key"] for r in group}),
            "paths": [r["relative_path"] for r in group],
        }
        for checksum, group in groups.items()
        if len(group) > 1
    ]
    crossing = [group for group in duplicates if len(group["official_splits"]) > 1]
    issue_rows = [
        {**row, "errors": " | ".join(row["errors"]), "warnings": " | ".join(row["warnings"])}
        for row in rows
        if row["errors"] or row["warnings"]
    ]
    fields = [
        "relative_path",
        "image_id",
        "class_key",
        "official_split",
        "width",
        "height",
        "format",
        "mode",
        "checksum",
        "errors",
        "warnings",
    ]
    csv_write(
        report_dir / "image_inventory.csv",
        [
            {**row, "errors": " | ".join(row["errors"]), "warnings": " | ".join(row["warnings"])}
            for row in rows
        ],
        fields,
    )
    csv_write(report_dir / "image_issues.csv", issue_rows, fields)
    csv_write(
        report_dir / "missing_images.csv", [{"image_id": name} for name in missing], ["image_id"]
    )
    csv_write(
        report_dir / "duplicates.csv",
        [
            {
                "checksum": group["checksum"],
                "relative_path": path,
                "group_size": group["file_count"],
                "official_splits": "|".join(group["official_splits"]),
                "classes": "|".join(group["class_keys"]),
            }
            for group in duplicates
            for path in group["paths"]
        ],
        ["checksum", "relative_path", "group_size", "official_splits", "classes"],
    )
    class_rows = []
    for key in classes:
        subset = [row for row in rows if row["class_key"] == key]
        class_rows.append(
            {
                "class_key": key,
                "total": len(subset),
                "valid": sum(not row["errors"] for row in subset),
                "errors": sum(bool(row["errors"]) for row in subset),
                "warnings": sum(bool(row["warnings"]) for row in subset),
                **Counter(
                    {
                        split: sum(r["official_split"] == split for r in subset)
                        for split in ("train", "test")
                    }
                ),
            }
        )
        if len(subset) != 1000:
            metadata_errors.append(f"Class {key} has {len(subset)} files instead of 1000")
    csv_write(
        report_dir / "per_class.csv",
        class_rows,
        ["class_key", "total", "valid", "errors", "warnings", "train", "test"],
    )
    summary = {
        "schema_version": "1.0",
        "root": str(root),
        "created_at": datetime.now(UTC).isoformat(),
        "total_files": len(rows),
        "valid_images": sum(not row["errors"] for row in rows),
        "error_images": sum(bool(row["errors"]) for row in rows),
        "warning_images": sum(bool(row["warnings"]) for row in rows),
        "unique_sha256": len(groups),
        "duplicate_groups": len(duplicates),
        "duplicate_files": sum(group["file_count"] for group in duplicates),
        "duplicate_excess": sum(group["file_count"] - 1 for group in duplicates),
        "official_train_test_duplicate_groups": len(crossing),
        "missing_images": len(missing),
        "official_split_counts": dict(Counter(membership.values())),
        "metadata_errors": metadata_errors,
        "dimension_rule": "warning if min<32, max>512, aspect>5; no raw files altered",
        "perceptual_hash_used": False,
        "split_counts": None,
        "manifest_dir": None,
        "ready_for_training_101": False,
        "blocking_reasons": [],
    }
    if summary["error_images"] or metadata_errors:
        summary["blocking_reasons"].append(
            "Image or metadata audit errors; original images preserved"
        )
    if crossing:
        summary["blocking_reasons"].append(
            "Exact SHA-256 duplicates cross official train/test: cannot preserve all official "
            "test images, exact requested counts and no cross-split duplicates simultaneously; "
            "no manifest published"
        )
    write_json(
        report_dir / "duplicates.json", {"groups": duplicates, "cross_official_split": crossing}
    )
    if not summary["blocking_reasons"]:
        try:
            summary["split_counts"] = create_manifest(
                rows, classes, root, destination, report_dir, seed
            )
            summary["manifest_dir"] = str(destination)
            summary["ready_for_training_101"] = True
        except (ValueError, AssertionError, FileExistsError) as exc:
            summary["blocking_reasons"].append(str(exc))
    write_json(report_dir / "summary.json", summary)
    write_json(
        report_dir / "image_issues.json",
        {"metadata_errors": metadata_errors, "missing_images": missing, "images": issue_rows},
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-food101", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT / "data/raw/food-101")
    parser.add_argument("--output", type=Path, default=ROOT / "data/splits/food101-101-v1")
    parser.add_argument("--reports", type=Path, default=ROOT / "artifacts/reports/food101_audit")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run = args.reports / datetime.now(UTC).strftime("run_%Y%m%dT%H%M%S_%fZ")
    protected = [p for p in (ROOT / "data/splits/v1").glob("*") if p.is_file()]
    protected += [ROOT / "artifacts/production/current.json"]
    protected += [p for p in (ROOT / "artifacts/models").rglob("*") if p.is_file()]
    hashes = {p: sha(p) for p in protected}
    with training_lock("food101_full_audit", args.reports, check_processes=False):
        result = audit(args.root, run, args.output, args.workers, args.seed)
    unchanged = all(sha(p) == digest for p, digest in hashes.items())
    result["poc_models_production_unchanged"] = unchanged
    write_json(run / "summary.json", result)
    assert unchanged, "Protected POC/artifact changed while auditing"
    print(f"Reports: {run}", flush=True)


if __name__ == "__main__":
    main()
