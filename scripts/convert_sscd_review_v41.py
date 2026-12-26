"""Convert a completed visual review file into SSCD-only duplicate candidates."""

import argparse
import hashlib
import json
from pathlib import Path

from food_assistant.v41.review import candidate_scores


def convert(source: Path, target: Path) -> dict:
    """Remove semantic review data and deduplicate SSCD pairs with class comparison."""
    payload = json.loads(source.read_text(encoding="utf-8"))
    rows = payload["rows"]
    image_ids = [row["image_id"] for row in rows]
    if not payload.get("full") or not image_ids or len(image_ids) != len(set(image_ids)):
        raise ValueError("Expected complete review with unique image IDs")
    image_id_set = set(image_ids)

    pairs = {}
    for row in rows:
        image_id = row["image_id"]
        for candidate_id, similarity in candidate_scores(row):
            if candidate_id not in image_id_set or candidate_id == image_id:
                raise ValueError("SSCD candidate is outside the reviewed image set")
            image_a, image_b = sorted((image_id, candidate_id))
            class_a, class_b = image_a.split("/", 1)[0], image_b.split("/", 1)[0]
            key = (image_a, image_b)
            record = {
                "image_a": image_a,
                "class_a": class_a,
                "image_b": image_b,
                "class_b": class_b,
                "similarity": float(similarity),
                "label_relation": "same_label" if class_a == class_b else "different_label",
                "review_status": "candidate_unverified",
            }
            if key not in pairs or record["similarity"] > pairs[key]["similarity"]:
                pairs[key] = record

    candidates = sorted(
        pairs.values(), key=lambda row: (-row["similarity"], row["image_a"], row["image_b"])
    )
    result = {
        "schema_version": "sscd-review-1.0",
        "method": "SSCD",
        "scope": "official_train",
        "full": True,
        "source_file": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "images_processed": len(image_ids),
        "directed_topk_candidates": sum(len(row["candidates"]) for row in rows),
        "unique_candidate_pairs": len(candidates),
        "same_label_pairs": sum(row["label_relation"] == "same_label" for row in candidates),
        "different_label_pairs": sum(
            row["label_relation"] == "different_label" for row in candidates
        ),
        "duplicate_threshold_calibrated": False,
        "human_verified": False,
        "candidates": candidates,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    """Convert a downloaded Kaggle review artifact to the SSCD-only review format."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    options = parser.parse_args()
    result = convert(options.source, options.target)
    summary = {key: value for key, value in result.items() if key != "candidates"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
