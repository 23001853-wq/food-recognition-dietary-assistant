"""Report SSCD cross-partition candidates without adapting models."""

import csv
import json
import os
from pathlib import Path

import numpy as np

from food_assistant.data_pipeline.atomic import atomic_write_json
from food_assistant.v41.index import load_index, save_index
from food_assistant.v41.inventory import digest
from food_assistant.v41.visual import run


def main():
    """Bind the exact demo split to a persistent Train gallery and post-run validation audit."""
    cfg = {
        **json.loads(Path("configs/v41/local.json").read_text()),
        **json.loads(Path("configs/v41/visual.json").read_text()),
    }
    work = Path(cfg["output"]) / json.loads(Path("configs/v41/demo.json").read_text())["run"]
    path = work / "development.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    keys = [r["image_id"] for r in rows]
    cache = run(
        cfg,
        Path(os.environ["LOCALAPPDATA"]) / "food-assistant/v41",
        work / "embeddings",
        development=keys,
    )
    vectors = np.vstack([np.load(p)["copy"] for p in sorted(cache.glob("*.npz"))])
    train = np.array([row["split"] == "train" for row in rows])
    gallery = [r["image_id"] for r in rows if r["split"] == "train"]
    queries = [r["image_id"] for r in rows if r["split"] == "val"]
    target = cache / "train_index"
    if not target.exists():
        save_index(target, gallery, vectors[train], cfg["sscd_hash"])
    index, ids = load_index(target, cfg["sscd_hash"])
    if ids != gallery:
        raise ValueError("Gallery drift")
    scores, indices = index.search(vectors[~train], cfg["k"])
    closest = [
        dict(query=i, nearest=ids[int(c[0])], score=float(s[0]))
        for i, c, s in zip(queries, indices, scores, strict=True)
    ]
    review = json.loads((cache / "review.json").read_text())
    if [r["image_id"] for r in review["rows"]] != keys:
        raise ValueError("Embedding order")
    result = dict(
        scope="development-only",
        source=digest(path),
        count=len(rows),
        cache=cache.as_posix(),
        seconds=review["seconds"],
        neighbors=sorted(closest, key=lambda r: -r["score"]),
        removed=0,
    )
    atomic_write_json(work / "visual_audit.json", result)
    print(len(rows), result["neighbors"][:3], flush=True)


if __name__ == "__main__":
    main()
