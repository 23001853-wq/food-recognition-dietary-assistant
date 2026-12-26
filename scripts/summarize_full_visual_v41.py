"""Summarize full Train inference without treating candidates as verified duplicates."""

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from food_assistant.data_pipeline.atomic import atomic_write_json
from food_assistant.v41.inventory import digest, official
from food_assistant.v41.review import candidate_scores

CONFIG = Path("configs/v41/local.json")
PIXEL_EVIDENCE = Path("reports/v4.1/phase_02/metrics.json")
DEFAULT_OUTPUT = Path("reports/v4.1/full_visual")


def summarize(review, official_ids, pixel_groups):
    """Measure known pixel-copy retrieval over a complete gallery."""
    rows = review["rows"]
    ids = [row["image_id"] for row in rows]
    if not review["full"] or ids != list(official_ids) or len(set(ids)) != len(ids):
        raise ValueError("Expected complete ordered Official Train gallery")
    by_id = {row["image_id"]: row for row in rows}
    neighbors = set()
    links = 0
    for row in rows:
        for other, _ in candidate_scores(row):
            if other not in by_id or other == row["image_id"]:
                raise ValueError("Retrieval outside Train or unexpected self-match")
            neighbors.add(tuple(sorted((row["image_id"], other))))
            links += 1
    pairs = {tuple(sorted(pair)) for group in pixel_groups for pair in combinations(group, 2)}
    if any(not set(pair) <= by_id.keys() for pair in pairs):
        raise ValueError("Pixel reference outside inference scope")
    hits = set()
    for pair in pairs:
        a, b = pair
        if b in dict(candidate_scores(by_id[a])) or a in dict(candidate_scores(by_id[b])):
            hits.add(pair)
    classes = Counter(key.split("/")[0] for key in ids)
    return dict(
        status="PASS",
        scope="full_official_train_inference",
        count=len(rows),
        classes=len(classes),
        class_distribution=dict(classes),
        device=review["device"],
        seconds=review["seconds"],
        dimensions=review["dimensions"],
        directed_topk_links=links,
        unique_neighbor_pairs=len(neighbors),
        pixel_reference_groups=len(pixel_groups),
        pixel_reference_pairs=len(pairs),
        known_pixel_pairs_retrieved=len(hits),
        known_pixel_pair_retrieval_fraction=len(hits) / len(pairs) if pairs else None,
        known_pixel_pair_misses=sorted(pairs - hits),
        excluded_by_this_stage=0,
        relabeled_by_this_stage=0,
        dataset_duplicate_precision=None,
        dataset_duplicate_recall=None,
        threshold_calibrated=False,
        limitation="Pixel-positive retrieval only. Near-duplicate quality is not verified",
    )


def main():
    """Publish measured full-gallery evidence only after complete inference artifacts exist."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    options = parser.parse_args()
    cfg = json.loads(CONFIG.read_text())
    ids, _ = official(cfg)
    groups = json.loads(PIXEL_EVIDENCE.read_text())["equal_pixels"]
    result = summarize(json.loads(options.review.read_text()), ids, groups)
    result.update(
        review_sha256=digest(options.review), pixel_reference_sha256=digest(PIXEL_EVIDENCE)
    )
    options.output.mkdir(parents=True, exist_ok=True)
    atomic_write_json(options.output / "full_metrics.json", result)
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "class_distribution"}, indent=2
        )
    )


if __name__ == "__main__":
    main()
