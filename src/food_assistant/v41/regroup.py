"""Split all Food-101 images again while keeping human-reviewed near duplicates together."""

import csv
import json
import tempfile
from collections import Counter, defaultdict
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

from food_assistant.data_pipeline.atomic import atomic_write_csv, atomic_write_json, resource_lock

from .inventory import digest, official
from .manifest import fingerprint
from .review import COPY_LABELS, DECISIONS, reconcile

SPLITS = ("train", "val", "test")
INDEPENDENT = "INDEPENDENT_IMAGE"
README = """# Food-101 {version}

All 101,000 images were split again. **The official Food-101 Test set is not preserved**:
results are not comparable with published Food-101 benchmarks, and any checkpoint trained on
Food-101 before this release (including v3 and the demo models) must not be scored on this Test.
ImageNet-pretrained weights remain usable.

HUMAN_VERIFIED covers only the {pairs} SSCD pairs with similarity >= {minimum}, by one reviewer.
Pairs below that score, and pairs outside the retrieved nearest neighbours, were not reviewed.

- Images with an identical file or pixel hash always count as copies (see review.json).
- Copies with the same class: one representative is kept.
- Same plate or uncertain pairs: every image is kept, inside one split.
- Any such link between different classes: the whole group is quarantined.

Images are referenced relative to data/raw/food-101 and are not copied or modified.
See evidence.json, leakage_audit.json, exclusions.json and checksums.json.
"""


def decide(expected, submission, amendments=()):
    """Return one human label per expected pair, rejecting foreign, blank or missing answers."""
    reconcile(expected, [submission])
    labels = {tuple(sorted((r["left"], r["right"]))): r["label"] for r in submission}
    for change in amendments:
        pair = tuple(sorted((change["left"], change["right"])))
        if labels.get(pair) != change["from"]:
            raise ValueError("Amendment does not match the submitted label")
        labels[pair] = change["to"]
    if labels.keys() != {tuple(sorted(p)) for p in expected} or not (
        set(labels.values()) <= DECISIONS
    ):
        raise ValueError("Review is incomplete")
    return labels


def identical_pairs(records):
    """Return pairs proven equal by file or pixel hash, whatever the visual review said."""
    pairs = set()
    for field in (1, 2):
        same = defaultdict(list)
        for key, record in records.items():
            if record[field]:
                same[record[field]].append(key)
        for members in same.values():
            pairs.update(combinations(sorted(members), 2))
    return pairs


def components(pairs):
    """Group images transitively, so A-B and B-C place all three together."""
    graph = defaultdict(set)
    for a, b in pairs:
        graph[a].add(b)
        graph[b].add(a)
    seen, groups = set(), []
    for start in sorted(graph):
        if start in seen:
            continue
        pending, group = [start], set()
        while pending:
            node = pending.pop()
            if node not in group:
                group.add(node)
                pending.extend(graph[node] - group)
        seen |= group
        groups.append(sorted(group))
    return groups


def assign(ids, labels, seed, test_fraction, val_fraction):
    """Return the split and group of each kept image, plus every exclusion with its reason."""
    universe = set(ids)
    if len(universe) != len(ids) or any(not set(pair) <= universe for pair in labels):
        raise ValueError("Invalid image IDs")
    linked = components(p for p, label in labels.items() if label != INDEPENDENT)
    removed = {}
    for group in linked:
        if len({i.split("/")[0] for i in group}) > 1:
            removed.update(
                {i: dict(image_id=i, reason="cross_label_group", related=group) for i in group}
            )
    for group in components(p for p, label in labels.items() if label in COPY_LABELS):
        for i in group[1:]:
            removed.setdefault(i, dict(image_id=i, reason="reviewed_copy", representative=group[0]))
    groups = [[i for i in group if i not in removed] for group in linked]
    grouped = {i for group in linked for i in group}
    groups = [g for g in groups if g] + [[i] for i in sorted(universe - grouped)]
    by_class = defaultdict(list)
    for group in groups:
        by_class[group[0].split("/")[0]].append(group)
    placement = {}
    for members in by_class.values():
        total = sum(map(len, members))
        room = dict(test=round(total * test_fraction), val=round(total * val_fraction))
        for group in sorted(members, key=lambda g: fingerprint([seed, g])):
            split = next((s for s in ("test", "val") if len(group) <= room[s]), "train")
            if split != "train":
                room[split] -= len(group)
            link = fingerprint(group) if len(group) > 1 else ""
            placement.update({i: (split, link) for i in group})
    return placement, [removed[i] for i in sorted(removed)]


def audit(rows, exclusions, ids, labels, scores, classes):
    """Reject incomplete accounting, repeated content and reviewed links across splits."""
    split = {r["image_id"]: r["split"] for r in rows}
    dropped = {r["image_id"] for r in exclusions}
    if len(split) != len(rows) or split.keys() & dropped or split.keys() | dropped != set(ids):
        raise ValueError("Incomplete image accounting")
    for field in ("checksum", "pixel_hash"):
        values = [r[field] for r in rows if r[field]]
        if len(values) != len(set(values)):
            raise ValueError(f"Repeated {field}")
    if any(not r["checksum"] for r in rows):
        raise ValueError("Missing checksum")
    for name in SPLITS:
        if {r["class_key"] for r in rows if r["split"] == name} != set(classes):
            raise ValueError("Incomplete class coverage")
    crossing = Counter(
        label
        for (a, b), label in labels.items()
        if split.get(a, 0) != split.get(b, 0)
        if a in split and b in split
    )
    if set(crossing) - {INDEPENDENT}:
        raise ValueError("Reviewed group crosses splits")
    bands = defaultdict(Counter)
    for pair, label in labels.items():
        bands[f"{min(int(scores[pair] * 20) / 20, 0.95):.2f}"][label] += 1
    return dict(
        count=len(rows),
        counts={s: sum(v == s for v in split.values()) for s in SPLITS},
        excluded=dict(Counter(r["reason"] for r in exclusions)),
        reviewed_pairs=len(labels),
        labels=dict(Counter(labels.values())),
        labels_by_similarity_band={k: dict(v) for k, v in sorted(bands.items(), reverse=True)},
        linked_pairs_across_splits=0,
        independent_pairs_across_splits=crossing[INDEPENDENT],
        repeated_checksums=0,
        unreviewed_below=min(scores.values()),
    )


def load_records(cfg, local):
    """Collect checksums from the saved Train inventory and V3 Test without reading images."""
    train, refs = official(local)
    folder = Path(cfg["inventory"])
    state = json.loads((folder / "state.json").read_text())
    if state["sample"] or not state["complete"] or state["scope"] != "train":
        raise ValueError("Incomplete inventory")
    records = {}
    for name, expected in state["files"].items():
        if digest(folder / name) != expected:
            raise ValueError("Inventory integrity failure")
        for row in json.loads((folder / name).read_text()):
            records[row["image_id"]] = ("train", row["file_hash"], row["pixel_hash"])
    if records.keys() != set(train) or any(records[i][1] != h for i, h in refs.items()):
        raise ValueError("Inventory mismatch")
    with (Path(local["v3"]) / "test.csv").open(newline="", encoding="utf-8") as stream:
        records.update({r["image_id"]: ("test", r["checksum"], "") for r in csv.DictReader(stream)})
    return records


def publish(cfg, local):
    """Validate the completed review, then atomically publish a new immutable split."""
    target = Path(cfg["target"])
    if target.exists():
        raise FileExistsError("Published releases are immutable")
    scores = {}
    with Path(cfg["candidates"]).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if float(row["similarity"]) >= cfg["minimum_similarity"]:
                scores[tuple(sorted((row["image_a"], row["image_b"])))] = float(row["similarity"])
    submission = json.loads(Path(cfg["review"]).read_text(encoding="utf-8"))
    labels = decide(scores, submission, cfg["amendments"])
    records = load_records(cfg, local)
    human = dict(labels)
    proven = identical_pairs(records)
    if not proven <= labels.keys():
        raise ValueError("Identical images missing from the review")
    labels.update(dict.fromkeys(proven, "EXACT_COPY"))
    overrides = [
        dict(left=a, right=b, human=human[a, b], effective="EXACT_COPY")
        for a, b in sorted(proven)
        if human[a, b] not in COPY_LABELS
    ]
    placement, exclusions = assign(
        list(records), labels, cfg["seed"], cfg["test_fraction"], cfg["val_fraction"]
    )
    classes = (Path(local["raw"]) / "meta/classes.txt").read_text().splitlines()
    class_id = {name: n for n, name in enumerate(classes)}
    reviewed = {i for pair in labels for i in pair}
    rows = [
        dict(
            image_id=i,
            relative_path=f"images/{i}.jpg",
            source_dataset="food101",
            class_id=class_id[i.split("/")[0]],
            class_key=i.split("/")[0],
            split=placement[i][0],
            checksum=records[i][1],
            pixel_hash=records[i][2],
            duplicate_group_id=placement[i][1],
            decision_status="HUMAN_REVIEWED" if i in reviewed else "NO_CANDIDATE",
            official_split=records[i][0],
            dataset_version=cfg["version"],
        )
        for i in sorted(placement)
    ]
    result = audit(rows, exclusions, records, labels, scores, classes)
    target.parent.mkdir(parents=True, exist_ok=True)
    with resource_lock(target), tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        staging = Path(temporary) / target.name
        staging.mkdir()
        fields = list(rows[0])
        atomic_write_json(staging / "manifest.json", rows)
        atomic_write_csv(staging / "dataset_manifest.csv", rows, fields)
        for split in SPLITS:
            part = [r for r in rows if r["split"] == split]
            atomic_write_csv(staging / f"{split}.csv", part, fields)
        atomic_write_json(staging / "exclusions.json", exclusions)
        atomic_write_json(staging / "class_mapping.json", dict(enumerate(classes)))
        atomic_write_json(
            staging / "class_distribution.json",
            {s: dict(Counter(r["class_key"] for r in rows if r["split"] == s)) for s in SPLITS},
        )
        atomic_write_json(staging / "leakage_audit.json", result)
        atomic_write_json(
            staging / "review.json",
            dict(
                reviewer=submission[0]["author"],
                amendments=cfg["amendments"],
                pairs=[
                    dict(left=a, right=b, label=label, similarity=scores[a, b])
                    for (a, b), label in sorted(human.items())
                ],
                hash_identity_overrides=overrides,
            ),
        )
        atomic_write_json(
            staging / "evidence.json",
            dict(
                version=cfg["version"],
                status="HUMAN_VERIFIED",
                review_scope=f"SSCD pairs with similarity >= {cfg['minimum_similarity']}",
                reviewers=1,
                split_policy="regrouped",
                official_test_preserved=False,
                created_at=datetime.now(UTC).isoformat(),
                manifest_sha256=digest(staging / "manifest.json"),
                candidates_sha256=digest(Path(cfg["candidates"])),
                review_sha256=digest(Path(cfg["review"])),
                inventory_state_sha256=digest(Path(cfg["inventory"]) / "state.json"),
                publisher_sha256=digest(Path(__file__)),
                config=cfg,
                counts=result["counts"],
                excluded=len(exclusions),
            ),
        )
        (staging / "README.md").write_text(
            README.format(
                version=cfg["version"], pairs=len(labels), minimum=cfg["minimum_similarity"]
            ),
            encoding="utf-8",
        )
        atomic_write_json(
            staging / "checksums.json",
            {p.name: digest(p) for p in sorted(staging.iterdir()) if p.is_file()},
        )
        if target.exists():
            raise FileExistsError("Concurrent publication")
        staging.rename(target)
    return target
