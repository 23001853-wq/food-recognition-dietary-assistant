"""Check group-aware splitting and its opt-in training guards with synthetic data."""

import csv
import json
from collections import Counter

import pytest
from PIL import Image

from food_assistant.v41 import jobs, training
from food_assistant.v41.inventory import digest
from food_assistant.v41.regroup import assign, audit, components, decide, identical_pairs

IDS = [f"{label}/{n:03}" for label in ("pizza", "sushi") for n in range(200)]


def _split(labels, ids=IDS):
    return assign(ids, labels, 42, 0.25, 0.075)


def _vote(pair, label):
    return dict(left=pair[0], right=pair[1], label=label, author="tester")


def test_transitive_group_shares_one_split():
    """Chained links must stay together even when one direct pair was judged independent."""
    chain = [(f"pizza/{n:03}", f"pizza/{n + 1:03}") for n in range(0, 40, 2)]
    chain += [(f"pizza/{n + 1:03}", f"pizza/{n + 100:03}") for n in range(0, 40, 2)]
    labels = dict.fromkeys(chain, "SAME_INSTANCE")
    labels[("pizza/000", "pizza/100")] = "INDEPENDENT_IMAGE"
    placed, removed = _split(labels)
    assert not removed and len(placed) == len(IDS)
    for group in components(chain):
        assert len(group) == 3 and len({placed[i] for i in group}) == 1


def test_copies_keep_one_image_and_cross_label_links_are_quarantined():
    """Copies keep a representative, while any cross-class group is removed entirely."""
    placed, removed = _split(
        {
            ("pizza/001", "pizza/002"): "EXACT_COPY",
            ("pizza/002", "pizza/003"): "TRANSFORMED_COPY",
            ("pizza/010", "sushi/010"): "UNCERTAIN",
            ("pizza/010", "pizza/011"): "EXACT_COPY",
        }
    )
    assert "pizza/001" in placed
    reasons = {r["image_id"]: r["reason"] for r in removed}
    assert reasons == {
        "pizza/002": "reviewed_copy",
        "pizza/003": "reviewed_copy",
        "pizza/010": "cross_label_group",
        "pizza/011": "cross_label_group",
        "sushi/010": "cross_label_group",
    }


def test_split_sizes_and_order_independence():
    """Fractions are met per class and input order cannot change assignments."""
    placed, _ = _split({})
    counts = Counter((i.split("/")[0], split) for i, (split, _) in placed.items())
    assert all(counts[c, "test"] == 50 and counts[c, "val"] == 15 for c in ("pizza", "sushi"))
    assert placed == _split({}, IDS[::-1])[0]


def test_review_must_be_complete_and_amendments_must_match():
    """Blank labels and stale amendments block publication."""
    pair = ("pizza/001", "pizza/002")
    with pytest.raises(ValueError, match="incomplete"):
        decide([pair], [_vote(pair, "")])
    with pytest.raises(ValueError, match="incomplete"):
        decide([pair, ("pizza/003", "pizza/004")], [_vote(pair, "UNCERTAIN")])
    change = dict(left=pair[0], right=pair[1], to="SAME_INSTANCE")
    change["from"] = "INDEPENDENT_IMAGE"
    assert decide([pair], [_vote(pair, "INDEPENDENT_IMAGE")], [change]) == {pair: "SAME_INSTANCE"}
    with pytest.raises(ValueError, match="Amendment"):
        decide([pair], [_vote(pair, "UNCERTAIN")], [change])


def test_identical_hashes_are_paired_and_missing_hashes_ignored():
    """File or pixel equality proves a copy, while absent pixel hashes prove nothing."""
    records = {
        "pizza/1": ("train", "a", "p"),
        "pizza/2": ("train", "b", "p"),
        "pizza/3": ("test", "b", ""),
        "pizza/4": ("test", "c", ""),
    }
    assert identical_pairs(records) == {("pizza/1", "pizza/2"), ("pizza/2", "pizza/3")}


def test_audit_rejects_linked_pair_across_splits():
    """An assignment bug must not reach publication."""
    rows = [
        dict(image_id=f"pizza/{n}", class_key="pizza", split=s, checksum=str(n), pixel_hash="")
        for n, s in enumerate(("train", "val", "test"))
    ]
    pair = ("pizza/0", "pizza/2")
    ids = [r["image_id"] for r in rows]
    args = (rows, [], ids)
    result = audit(*args, {pair: "INDEPENDENT_IMAGE"}, {pair: 0.7}, ["pizza"])
    assert result["independent_pairs_across_splits"] == 1
    with pytest.raises(ValueError, match="crosses"):
        audit(*args, {pair: "SAME_INSTANCE"}, {pair: 0.7}, ["pizza"])


def _release(tmp_path):
    raw = tmp_path / "raw"
    (raw / "images/pizza").mkdir(parents=True)
    (raw / "meta").mkdir()
    records = []
    for n, split in enumerate(("train", "val", "test")):
        path = raw / f"images/pizza/{n}.jpg"
        Image.new("RGB", (8, 8), (n * 40, 0, 0)).save(path)
        records.append(
            dict(
                image_id=f"pizza/{n}",
                relative_path=f"images/pizza/{n}.jpg",
                class_id=0,
                split=split,
                checksum=digest(path),
            )
        )
    # The new Train image was official Test, and the new Test image was official Train.
    (raw / "meta/train.txt").write_text("pizza/1\npizza/2")
    (raw / "meta/test.txt").write_text("pizza/0")
    folder = tmp_path / "release"
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps(records))
    evidence = dict(
        manifest_sha256=digest(folder / "manifest.json"),
        status="HUMAN_VERIFIED",
        split_policy="regrouped",
    )
    (folder / "evidence.json").write_text(json.dumps(evidence))
    return raw, folder, records


def _config(tmp_path, raw, rows, **extra):
    path = tmp_path / "rows.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return dict(manifest=str(path), raw=str(raw), labels=["pizza"], **extra)


def test_training_uses_release_test_only_when_bound(tmp_path):
    """The opt-in protects the new Test, and the default still protects the official Test."""
    raw, folder, records = _release(tmp_path)
    release = folder / "manifest.json"
    bound = dict(split_manifest=str(release), split_manifest_sha256=digest(release))
    assert len(training.validate(_config(tmp_path, raw, records[:2], **bound))[0]) == 2
    with pytest.raises(ValueError, match="official training pool"):
        training.validate(_config(tmp_path, raw, records[:2]))
    leaked = [dict(records[2], split="train"), records[1]]
    with pytest.raises(ValueError, match="official training pool"):
        training.validate(_config(tmp_path, raw, leaked, **bound))
    swapped = [dict(records[0], split="val"), dict(records[1], split="train")]
    with pytest.raises(ValueError, match="differs from release"):
        training.validate(_config(tmp_path, raw, swapped, **bound))
    bound["split_manifest_sha256"] = "0"
    with pytest.raises(ValueError, match="changed"):
        training.validate(_config(tmp_path, raw, records[:2], **bound))


def test_jobs_require_explicit_regrouped_policy(tmp_path):
    """A regrouped release cannot be loaded through the default official policy."""
    _, folder, records = _release(tmp_path)
    allowed = [r["image_id"] for r in records]
    assert len(jobs._manifest(folder, allowed, False, "regrouped")) == 2
    with pytest.raises(ValueError, match="selected explicitly"):
        jobs._manifest(folder, allowed, False)
