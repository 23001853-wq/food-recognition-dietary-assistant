"""Explain val predictions with Grad-CAM; Test images are never opened."""

import csv
import json

import matplotlib
import numpy as np
import torch
from PIL import Image, ImageOps

from food_assistant.config import PROJECT_ROOT
from food_assistant.ml.gradcam import grad_cam
from food_assistant.v41.demo import load_demo

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUTPUT = PROJECT_ROOT / "artifacts/reports/v43/cv-experiments"


def main():
    """Pick cases by a fixed rule: most confident right and wrong answers of distinct classes."""
    with (PROJECT_ROOT / "artifacts/reports/v43/final-test/val_predictions.csv").open(
        encoding="utf-8"
    ) as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: -float(r["confidence"]))
    settings = json.loads((PROJECT_ROOT / "configs/v43/demo.json").read_text(encoding="utf-8"))
    cfg, model, transform = load_demo(PROJECT_ROOT / settings["export"])
    mean, std = (np.array(cfg["preprocessing"][k]) for k in ("mean", "std"))
    figure, axes = plt.subplots(4, 4, figsize=(13, 13.6))
    for block, right in enumerate((True, False)):
        seen, chosen = set(), []
        for row in rows:
            if (row["truth"] == row["predicted"]) == right and row["truth"] not in seen:
                seen.add(row["truth"])
                chosen.append(row)
        for column, row in enumerate(chosen[:8]):
            path = PROJECT_ROOT / "data/raw/food-101/images" / f"{row['image_id']}.jpg"
            with Image.open(path) as source:
                batch = transform(ImageOps.exif_transpose(source).convert("RGB"))[None]
            heat, index, score = grad_cam(model, batch)
            if cfg["labels"][index] != row["predicted"]:
                raise ValueError(f"Prediction changed: {row['image_id']}")
            axis = axes[block * 2 + column // 4, column % 4]
            axis.imshow(np.clip(batch[0].permute(1, 2, 0).numpy() * std + mean, 0, 1))
            axis.imshow(heat, cmap="jet", alpha=0.42)
            title = f"{row['predicted']} ({score:.0%})".replace("_", " ")
            if not right:
                title = f"Đoán: {title}\nNhãn: {row['truth'].replace('_', ' ')}"
            axis.set_title(title, fontsize=11, color="darkgreen" if right else "firebrick")
            axis.axis("off")
    figure.suptitle("Grad-CAM trên val: 8 ảnh đoán đúng (trên), 8 ảnh đoán sai (dưới)", fontsize=15)
    figure.tight_layout()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT / "gradcam.png", dpi=110)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
