"""Build a local gallery with no image uploads or external assets."""

import json
import sys
from pathlib import Path

from food_assistant.ml.near_duplicate import SimilarityPolicy, hamming_distance, perceptual_hash
from food_assistant.v41.inventory import canonical, official
from food_assistant.v41.review import candidate_scores


def gallery(cfg: dict, review: Path) -> str:
    """Present all smoke candidates and an unretrieved control per query."""
    allowed = set(official(cfg)[0])
    rows = json.loads(review.read_text())["rows"]
    ids = [r["image_id"] for r in rows]
    if not set(ids) <= allowed:
        raise ValueError("Unexpected sample")
    hashes = {
        i: perceptual_hash(
            canonical((Path(cfg["raw"]) / "images" / f"{i}.jpg").read_bytes()), SimilarityPolicy()
        )
        for i in ids
    }
    base = Path(cfg["raw"]).resolve().as_uri()
    cards = []
    for row in rows:
        key = row["image_id"]
        candidates = candidate_scores(row)
        excluded = {key} | {i for i, _ in candidates}
        control = next(i for i in reversed(ids) if i not in excluded)
        panels = (
            [(key, "Query")] + [(i, f"{s:.4f}") for i, s in candidates] + [(control, "Control")]
        )
        cards.append(
            f"<section><h2>{key}</h2><div>"
            + "".join(
                f'<figure><img loading="lazy" src="{base}/images/{i}.jpg">'
                f"<br>{i}<br>{v} · Hamming {hamming_distance(hashes[key], hashes[i])}</figure>"
                for i, v in panels
            )
            + "</div></section>"
        )
    return """<!doctype html><meta charset=utf-8><title>V4.1 Train review</title>
<style>body{font:15px system-ui;background:#f4f6f8;color:#123;padding:2%}
section{background:white;padding:1em;margin:1em 0}div{display:flex;overflow:auto}
figure{margin:6px;font-size:12px}img{height:160px;width:160px;object-fit:contain}</style>
<h1>Food-101 · Train</h1>Query / SSCD top 5 / Control. Điểm cosine không phải xác suất.
Không dùng thứ hạng làm nhãn thật.""" + "".join(cards)


if __name__ == "__main__":
    cfg = json.loads(Path("configs/v41/local.json").read_text())
    target = Path("artifacts/reports/v41/review.html")
    target.write_text(gallery(cfg, Path(sys.argv[1])), encoding="utf8")
