"""Execute the authorized full Train extraction locally when Kaggle allocation is delayed."""

import json
import os
from pathlib import Path

import numpy as np

from food_assistant.data_pipeline.atomic import atomic_write_json
from food_assistant.v41.index import load_index, save_index
from food_assistant.v41.inventory import digest
from food_assistant.v41.visual import run

LOCAL = Path("configs/v41/local.json")
VISUAL = Path("configs/v41/visual.json")
FALLBACK = Path("configs/v41/visual_fallback.json")


def main():
    """Reuse verified pretrained weights, checkpoint every batch and publish only full results."""
    cfg = {
        **json.loads(LOCAL.read_text()),
        **json.loads(VISUAL.read_text()),
        **json.loads(FALLBACK.read_text()),
    }
    weights = Path(os.environ["LOCALAPPDATA"]) / "food-assistant/v41"
    report = Path(cfg["report"])
    report.mkdir(parents=True, exist_ok=True)
    folder = run(cfg, weights, Path(cfg["output"]), full=True, allow_cpu_full=True)
    review = json.loads((folder / "review.json").read_text())
    ids = [row["image_id"] for row in review["rows"]]
    vectors = np.vstack([np.load(path)["copy"] for path in sorted(folder.glob("*.npz"))])
    index = folder / "faiss"
    if not index.exists():
        save_index(index, ids, vectors, cfg["sscd_hash"])
    load_index(index, cfg["sscd_hash"])
    if not review["full"] or len(ids) != vectors.shape[0]:
        raise ValueError("Incomplete full-data coverage")
    atomic_write_json(
        report / "completion.json",
        dict(
            status="PASS",
            images=len(ids),
            full=True,
            device=review["device"],
            environment="local",
            source_sha256=digest(Path("src/food_assistant/v41/visual.py")),
            model_hashes={"sscd": cfg["sscd_hash"]},
            review=str(folder / "review.json"),
            seconds=review["seconds"],
            near_duplicate_pairs=sum(len(row["candidates"]) for row in review["rows"]),
            different_label_pairs=sum(
                candidate["label_relation"] == "different_label"
                for row in review["rows"]
                for candidate in row["candidates"]
            ),
            removed=0,
            relabeled=0,
            duplicate_quality_independently_validated=False,
        ),
    )
    print("Full SSCD duplicate search completed", len(ids), folder, flush=True)


if __name__ == "__main__":
    main()
