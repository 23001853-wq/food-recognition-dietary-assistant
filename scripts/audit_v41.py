"""Produce Train-only review evidence and nutrition source coverage."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from food_assistant.data_pipeline.atomic import atomic_write_json
from food_assistant.v41.inventory import digest, official


def nutrition(root: Path, labels: list[str]) -> dict:
    """Require a reviewed source, matching version and explicit nutrient units."""
    with (root / "curated_mapping.csv").open(encoding="utf8") as f:
        keys = {r["dataset_key"]: r for r in csv.DictReader(f) if r["is_default"] == "true"}
    with (root / "source_catalog.csv").open(encoding="utf8") as f:
        sources = list(csv.DictReader(f))
    nutrients = ["kcal_per_100g", "protein_per_100g", "fat_per_100g", "carbohydrate_per_100g"]
    return {
        label: next(
            (
                dict(
                    status="mapped",
                    source=s["source_name"],
                    url=s["provenance_url"],
                    version=s["source_version"],
                    id=s["source_record_id"],
                    units=nutrients,
                )
                for s in sources
                if label in keys
                and all(
                    s[k] == keys[label][k]
                    for k in ("source_name", "source_version", "source_record_id")
                )
                and s["reviewed"] == "true"
                and s["provenance_url"]
                and all(float(s[k]) >= 0 for k in nutrients)
            ),
            dict(status="no_reviewed_reference"),
        )
        for label in labels
    }


def summary(cfg: dict, folder: Path) -> dict:
    """Audit all shard hashes and sequence without reading test pixels."""
    state = json.loads((folder / "state.json").read_text())
    train, refs = official(cfg)
    groups = defaultdict(list)
    missing = []
    seen = []
    if state["sample"] or not state["complete"]:
        raise ValueError("Incomplete inventory")
    for name, value in sorted(state["files"].items()):
        if digest(folder / name) != value:
            raise ValueError(name)
        for row in json.loads((folder / name).read_text()):
            seen.append(row["image_id"])
            groups[row["pixel_hash"]].append(row["image_id"])
            if row["image_id"] not in refs:
                missing.append(row["image_id"])
            elif row["file_hash"] != refs[row["image_id"]]:
                raise ValueError("Mismatch")
    if train != seen:
        raise ValueError("Missing records")
    return dict(
        count=len(seen),
        v3_matches=len(refs),
        no_v3_reference=missing,
        equal_pixels=[g for g in groups.values() if len(g) > 1],
    )


if __name__ == "__main__":
    config = json.loads(Path("configs/v41/local.json").read_text())
    labels = (Path(config["raw"]) / "meta/classes.txt").read_text().splitlines()
    evidence = nutrition(Path("data/nutrition"), labels)
    atomic_write_json(Path("reports/v4.1/phase_13/coverage.json"), evidence)
    print(len(labels), sum(v["status"] == "mapped" for v in evidence.values()))
    if len(sys.argv) > 1:
        result = summary(config, Path(sys.argv[1]))
        atomic_write_json(Path("reports/v4.1/phase_02/metrics.json"), result)
        print(result)
