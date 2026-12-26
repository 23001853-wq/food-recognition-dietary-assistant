"""Measure quality on all val images and filter effects on a class-balanced val sample."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image, ImageOps
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from food_assistant.config import PROJECT_ROOT
from food_assistant.ml.quality import FILTERS, measure_noise, measure_quality, standardize
from food_assistant.v41.demo import load_demo

OUTPUT = PROJECT_ROOT / "artifacts/reports/v43/cv-experiments"
NOISES = ("clean", "gaussian", "salt_pepper")


def rows(split="val"):
    """Read the rows of one split; experiments use val only."""
    with (PROJECT_ROOT / f"data/splits/v4.3-r1/{split}.csv").open(encoding="utf-8") as stream:
        return [r for r in csv.DictReader(stream) if r["split"] == split]


def load(row):
    with Image.open(PROJECT_ROOT / "data/raw/food-101" / row["relative_path"]) as image:
        return standardize(ImageOps.exif_transpose(image))


def add_noise(rgb, name, seed):
    """Add reproducible Gaussian (sigma 20) or 5% salt-and-pepper noise."""
    if name == "clean":
        return rgb
    random = np.random.default_rng(seed)
    if name == "gaussian":
        noisy = rgb + random.normal(0, 20, rgb.shape)
        return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
    noisy, draw = rgb.copy(), random.random(rgb.shape[:2])
    noisy[draw < 0.025], noisy[draw > 0.975] = 0, 255
    return noisy


def save(name, records):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, records[0])
        writer.writeheader()
        writer.writerows(records)


def quality(split="val"):
    """Store label-free quality and noise estimates for every image of one split."""

    def one(row):
        rgb = load(row)
        return dict(image_id=row["image_id"], **measure_quality(rgb), **measure_noise(rgb))

    with ThreadPoolExecutor(6) as executor:
        save(f"quality_{split}.csv", list(executor.map(one, rows(split))))


def filters(shard, shards, per_class):
    """Classify each noise and filter combination; images are split into tune and check halves."""
    settings = json.loads((PROJECT_ROOT / "configs/v43/demo.json").read_text(encoding="utf-8"))
    cfg, model, transform = load_demo(PROJECT_ROOT / settings["export"])
    groups = {}
    for row in rows():
        groups.setdefault(row["class_key"], []).append(row)
    chosen = []
    for members in groups.values():
        members.sort(key=lambda r: hashlib.sha256(f"cv42:{r['image_id']}".encode()).digest())
        chosen.extend(
            (row, "tune" if n % 2 else "check") for n, row in enumerate(members[:per_class])
        )
    records = []

    def prepare(item):
        number, (row, half) = item
        clean, found = load(row), []
        for noise in NOISES:
            noisy = add_noise(clean, noise, number)
            estimate = measure_noise(noisy)
            for name, apply in FILTERS.items():
                result = apply(noisy)
                quality = dict(psnr="", ssim="")
                if noise != "clean" and number % 4 == 0:
                    quality = dict(
                        psnr=peak_signal_noise_ratio(clean, result, data_range=255),
                        ssim=structural_similarity(clean, result, channel_axis=2, data_range=255),
                    )
                record = dict(image_id=row["image_id"], half=half, noise=noise, filter=name)
                found.append(
                    (transform(Image.fromarray(result)), {**record, **estimate, **quality})
                )
        return row["class_key"], found

    mine = [item for item in enumerate(chosen) if item[0] % shards == shard]
    with ThreadPoolExecutor(4) as executor, torch.inference_mode():
        for done, (truth, found) in enumerate(executor.map(prepare, mine), 1):
            scores = model(torch.stack([tensor for tensor, _ in found])).softmax(1)
            values, ids = scores.max(1)
            for (_, record), value, index in zip(found, values.tolist(), ids.tolist()):
                predicted = cfg["labels"][index]
                records.append({**record, "correct": int(predicted == truth), "score": value})
            if done % 100 == 0:
                print(f"{done}/{len(mine)}", flush=True)
    save(f"filters_{shard}.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["quality", "filters"])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--per-class", type=int, default=20)
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    options = parser.parse_args()
    torch.set_num_threads(4)
    if options.stage == "quality":
        quality(options.split)
    else:
        filters(options.shard, options.shards, options.per_class)
