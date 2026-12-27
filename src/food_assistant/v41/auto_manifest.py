"""Conservative machine-only V4 development manifest with explicit limits."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from food_assistant.data_pipeline.atomic import atomic_write_json
from food_assistant.v41.inventory import digest, official


def build(cfg, inventory_dir, output_dir, validation_fraction=0.1, seed=42, development_ids=()):
    """Deduplicate only equal normalized pixels and stratify deterministic groups."""
    if not 0 < validation_fraction < 1:
        raise ValueError("Invalid validation fraction")
    train_ids, refs = official(cfg)
    development = set(development_ids)
    meta = Path(cfg["raw"]) / "meta"
    class_ids = {
        label: i for i, label in enumerate((meta / "classes.txt").read_text().splitlines())
    }
    with (Path(cfg["v3"]) / "test.csv").open(encoding="utf8", newline="") as stream:
        test_rows = list(csv.DictReader(stream))
    protected = {r["checksum"] for r in test_rows}
    root = Path(inventory_dir)
    state = json.loads((root / "state.json").read_text())
    if state["scope"] != "train" or state["sample"] or not state["complete"]:
        raise ValueError("Requires complete official Train inventory")
    by_id = {}
    for name, expected in state["files"].items():
        path = root / name
        if digest(path) != expected:
            raise ValueError("Corrupt inventory shard")
        for row in json.loads(path.read_text()):
            if row["image_id"] in by_id:
                raise ValueError("Duplicate inventory ID")
            by_id[row["image_id"]] = row
    if set(by_id) != set(train_ids) or not development <= by_id.keys():
        raise ValueError("Inventory does not cover official Train")
    if any(by_id[key]["file_hash"] != value for key, value in refs.items()):
        raise ValueError("Inventory checksum mismatch")
    pixels = defaultdict(list)
    for image_id, row in by_id.items():
        pixels[row["pixel_hash"]].append(image_id)
    exclusions = []
    selected = []
    groups = []
    for group in pixels.values():
        group = sorted(group)
        labels = {i.split("/")[0] for i in group}
        if any(by_id[i]["file_hash"] in protected for i in group):
            exclusions.extend(
                dict(image_id=i, reason="official_test_checksum_overlap") for i in group
            )
            continue
        if len(labels) > 1:
            exclusions.extend(
                dict(
                    image_id=i,
                    reason="exact_pixel_cross_label_requires_label_review",
                    status="AI_REVIEWED_PROVISIONAL",
                )
                for i in group
            )
            continue
        representative = group[0]
        if development.intersection(group):
            development.add(representative)
        selected.append(representative)
        gid = hashlib.sha256("\n".join(group).encode()).hexdigest()
        groups.append((gid, group))
        exclusions.extend(
            dict(
                image_id=i,
                reason="exact_pixel_same_label_duplicate",
                representative=representative,
                status="AI_REVIEWED_PROVISIONAL",
            )
            for i in group
            if i != representative
        )
    rows_by_class = defaultdict(list)
    for gid, group in groups:
        representative = group[0]
        rows_by_class[representative.split("/")[0]].append((gid, representative))
    rows = []
    for label, items in sorted(rows_by_class.items()):
        items.sort(key=lambda item: hashlib.sha256(f"{seed}:{item[0]}".encode()).digest())
        val_count = max(1, round(len(items) * validation_fraction))
        candidates = [gid for gid, key in items if key not in development]
        if len(candidates) < val_count or val_count >= len(items):
            raise ValueError("Insufficient independent groups")
        val_groups = set(candidates[:val_count])
        for gid, image_id in items:
            info = by_id[image_id]
            rows.append(
                dict(
                    image_id=image_id,
                    relative_path=info["relative_path"],
                    source_dataset="food101",
                    class_id=class_ids[label],
                    class_key=label,
                    split="val" if gid in val_groups else "train",
                    checksum=info["file_hash"],
                    pixel_hash=info["pixel_hash"],
                    duplicate_group_id=gid,
                    semantic_status="NOT_REVIEWED",
                    quality_status=info["quality_status"],
                    decision_status="AI_REVIEWED_PROVISIONAL",
                )
            )
    rows.sort(key=lambda r: r["image_id"])
    if [r["image_id"] for r in test_rows] != [
        i for i in (Path(cfg["raw"]) / "meta/test.txt").read_text().splitlines()
    ]:
        raise ValueError("Official Test drift")
    if set(selected) & {r["image_id"] for r in test_rows}:
        raise ValueError("Test overlap")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    payload = rows + test_rows
    (output / "manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf8")
    atomic_write_json(output / "exclusions.json", exclusions)
    evidence = dict(
        status="AI_REVIEWED_PROVISIONAL",
        human_verified=False,
        policy="Exact RGB grouping, quarantine label conflicts and known Test overlaps",
        seed=seed,
        validation_fraction=validation_fraction,
        train=sum(r["split"] == "train" for r in rows),
        val=sum(r["split"] == "val" for r in rows),
        development_ids=sorted(development),
        official_test=len(test_rows),
        excluded=len(exclusions),
        test_untouched=True,
        transform_similarity="not adjudicated",
        manifest_sha256=digest(output / "manifest.json"),
    )
    atomic_write_json(output / "evidence.json", evidence)
    return evidence
