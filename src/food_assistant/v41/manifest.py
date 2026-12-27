"""Immutable manifest preparation gated by independently reviewed evidence."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from food_assistant.data_pipeline.atomic import atomic_write_json, resource_lock
from food_assistant.v41.review import COPY_LABELS, DECISIONS, copy_groups


def fingerprint(value):
    """Bind canonical JSON evidence without reading raw images."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def audit(rows, official_test):
    """Require unchanged ordered Test records and disjoint IDs and capture groups."""
    if [r for r in rows if r["split"] == "test"] != official_test:
        raise ValueError("Protected test changed")
    ids = [r["image_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate IDs")
    groups = defaultdict(set)
    for row in rows:
        if row["split"] not in {"train", "val", "test"}:
            raise ValueError("Invalid split")
        for field in ("duplicate_group_id", "source_group_id"):
            if row.get(field):
                groups[(field, row[field])].add(row["split"])
    if any(len(splits) > 1 for splits in groups.values()):
        raise ValueError("Group leakage")
    return dict(
        count=len(rows),
        counts={s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")},
    )


def build_manifest(train_rows, official_test_rows, reviews, policy, development_ids):
    """Assign entire related components together; preserve all protected Test records."""
    if (
        not policy.get("locked")
        or policy.get("review_status") != "HUMAN_VERIFIED"
        or policy.get("test_used_for_tuning") is not False
        or policy.get("review_fingerprint") != fingerprint(reviews)
        or not 0 < policy["validation_fraction"] < 1
    ):
        raise ValueError("HUMAN_REVIEW_REQUIRED or unlocked policy")
    train = {r["image_id"]: r for r in train_rows}
    test = {r["image_id"] for r in official_test_rows}
    if len(train) != len(train_rows) or set(train) & test or not set(development_ids) <= set(train):
        raise ValueError("Invalid input IDs")
    universe = set(train) | test
    decisions = {}
    for row in reviews:
        pair = tuple(sorted((row["left"], row["right"])))
        if (
            pair[0] == pair[1]
            or not set(pair) <= universe
            or pair in decisions
            or row["label"] not in DECISIONS - {"UNCERTAIN"}
            or not row.get("reviewer")
            or row.get("source") != "human"
        ):
            raise ValueError("Unresolved or invalid human review")
        decisions[pair] = row["label"]
    copy_groups(decisions)
    edges = defaultdict(set)
    for (a, b), label in decisions.items():
        if label in COPY_LABELS | {"SAME_INSTANCE"}:
            edges[a].add(b)
            edges[b].add(a)
    # Source groups also constrain split membership, without authorizing deletion.
    source_groups = defaultdict(list)
    for row in [*train_rows, *official_test_rows]:
        if row.get("source_group_id"):
            source_groups[row["source_group_id"]].append(row["image_id"])
    for members in source_groups.values():
        for member in members:
            edges[member].update(members)
    seen = set()
    components = []
    for start in sorted(universe):
        if start in seen:
            continue
        pending = [start]
        component = set()
        while pending:
            node = pending.pop()
            if node not in component:
                component.add(node)
                pending.extend(edges[node] - component)
        seen.update(component)
        components.append(component)
    kept = []
    excluded = []
    buckets = defaultdict(list)
    for component in components:
        members = sorted(component & set(train))
        if component & test:
            excluded.extend(dict(image_id=i, reason="related_to_protected_test") for i in members)
        elif members:
            labels = {train[i]["class_key"] for i in members}
            if len(labels) != 1:
                excluded.extend(
                    dict(image_id=i, reason="label_conflict_review_required") for i in members
                )
            else:
                buckets[next(iter(labels))].append(members)
    for label, groups in sorted(buckets.items()):
        ordered = sorted(groups, key=lambda g: fingerprint([policy["seed"], g]))
        target = sum(map(len, ordered)) * policy["validation_fraction"]
        count = 0
        for members in ordered:
            split = "val" if count < target and not set(members) & set(development_ids) else "train"
            if split == "val":
                count += len(members)
            kept.extend(
                dict(train[i], split=split, source_group_id=fingerprint(members)) for i in members
            )
        if not any(r["class_key"] == label and r["split"] == "train" for r in kept):
            raise ValueError("Insufficient training groups")
    rows = kept + official_test_rows
    audit(rows, official_test_rows)
    return rows, excluded


def publish_manifest(target: Path, rows, official_test, evidence):
    """Publish a new directory only after audit, retaining immutable prior versions."""
    if evidence.get("status") != "HUMAN_VERIFIED" or evidence.get(
        "manifest_fingerprint"
    ) != fingerprint(rows):
        raise ValueError("Invalid publication evidence")
    result = audit(rows, official_test)
    with resource_lock(target):
        target.mkdir(parents=True, exist_ok=False)
        atomic_write_json(target / "manifest.json", rows)
        atomic_write_json(target / "evidence.json", dict(evidence, audit=result))
    return target
