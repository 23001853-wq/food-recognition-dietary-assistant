"""Segment food in ten classes, then train paired classifiers with and without background.

Uses only train and val rows of v4.3-r1. Test images are never opened.
"""

import csv
import hashlib
import importlib.util
import json
import random
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CONFIG = json.loads("__CONFIG__")
REGIONS = "__REGIONS__"
SOURCES = {
    "IDEA-Research/grounding-dino-tiny": (
        "a2bb814dd30d776dcf7e30523b00659f4f141c71",
        "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3",
    ),
    "facebook/sam-vit-base": (
        "70c1a07f894ebb5b307fd9eaaee97b9dfc16068f",
        "892c410e496344e527255ccdcb2cb7244a609acb5389c7c4fdba1288f861c579",
    ),
}
CNN_SHA = "7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def segment(rows, raw, work, cache, cfg, predictor, regions):
    """Save raw and cleaned masks plus one resized picture per arm."""
    import numpy as np
    from PIL import Image, ImageOps

    def store(row, image, boxes, mask):
        cleaned = regions.clean_mask(mask, cfg)
        for kind, value in (("raw", mask), ("clean", cleaned)):
            if row["split"] == "val":
                path = work / "masks" / kind / f"{row['image_id']}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(value.astype(np.uint8) * 255).save(path)
        status = "rgb"
        for arm in cfg["arms"]:
            picture, state = regions.region_input(image, cleaned, arm, cfg)
            status = state if arm != "rgb" else status
            scale = 288 / min(picture.size)
            size = tuple(max(1, round(side * scale)) for side in picture.size)
            path = cache / arm / f"{row['image_id']}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            picture.resize(size, Image.Resampling.BICUBIC).save(path, quality=95)
        return dict(
            image_id=row["image_id"],
            split=row["split"],
            boxes=len(boxes),
            raw_area=round(float(mask.mean()), 5),
            clean_area=round(float(cleaned.mean()), 5),
            status=status,
        )

    pending, started = [], time.time()
    with ThreadPoolExecutor(4) as executor:
        for number, row in enumerate(rows, 1):
            path = raw / row["relative_path"]
            if sha256(path) != row["checksum"]:
                raise ValueError(f"Image changed: {row['image_id']}")
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            boxes, mask = predictor(image)
            pending.append(executor.submit(store, row, image, boxes, mask))
            if number % 250 == 0:
                print(f"segment {number}/{len(rows)} {time.time() - started:.0f}s", flush=True)
        records = [future.result() for future in pending]
    write_csv(work / "regions.csv", records)
    return records


def train(arm, seed, rows, cache, work, cfg, weights, device):
    """Fine-tune one EfficientNet-B0; every arm shares order, schedule and transforms."""
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision.models import efficientnet_b0

    from food_assistant.ml.transforms import build_transform, preprocessing

    labels = cfg["classes"]

    class Pictures(Dataset):
        def __init__(self, split):
            self.rows = [r for r in rows if r["split"] == split]
            self.transform = build_transform(preprocessing("efficientnet_b0"), split == "train")

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            row = self.rows[index]
            with Image.open(cache / arm / f"{row['image_id']}.jpg") as image:
                return self.transform(image.convert("RGB")), labels.index(row["class_key"])

    random.seed(seed)
    torch.manual_seed(seed)
    model = efficientnet_b0()
    if weights:
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, len(labels))
    model.to(device)
    workers = 4 if device == "cuda" else 0
    training = DataLoader(
        Pictures("train"),
        cfg["batch"],
        shuffle=True,
        num_workers=workers,
        generator=torch.Generator().manual_seed(seed),
    )
    validation = Pictures("val")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    total = cfg["epochs"] * len(training)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    for _ in range(cfg["epochs"]):
        model.train()
        for images, targets in training:
            optimizer.zero_grad()
            with torch.autocast(device, enabled=device == "cuda"):
                loss = loss_fn(model(images.to(device)), targets.to(device))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
    # The last epoch is scored, so val is not used to pick a checkpoint.
    model.eval()
    predicted = []
    with torch.inference_mode():
        for images, _ in DataLoader(validation, cfg["batch"], num_workers=workers):
            predicted.extend(model(images.to(device)).argmax(1).tolist())
    if seed == cfg["seeds"][0]:
        torch.save(model.state_dict(), work / f"{arm}.pth")
    return [
        dict(
            image_id=r["image_id"],
            truth=r["class_key"],
            predicted=labels[p],
            arm=arm,
            seed=seed,
        )
        for r, p in zip(validation.rows, predicted, strict=True)
    ]


def experiment(rows, raw, work, cache, cfg, predictor, regions, weights, device):
    """Run every arm and seed, saving predictions after each run."""
    work.mkdir(parents=True, exist_ok=True)
    records = segment(rows, raw, work, cache, cfg, predictor, regions)
    predictions, summary = [], []
    for seed in cfg["seeds"]:
        for arm in cfg["arms"]:
            started = time.time()
            found = train(arm, seed, rows, cache, work, cfg, weights, device)
            predictions.extend(found)
            accuracy = sum(r["truth"] == r["predicted"] for r in found) / len(found)
            seconds = round(time.time() - started, 1)
            summary.append(dict(arm=arm, seed=seed, accuracy=accuracy, seconds=seconds))
            print(json.dumps(summary[-1]), flush=True)
            write_csv(work / "predictions.csv", predictions)
            result = dict(
                runs=summary,
                config=cfg,
                fallback=sum(r["status"] == "fallback" for r in records),
                images=len(records),
                test_opened=False,
            )
            (work / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def load_regions(folder):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "regions_v43.py"
    path.write_text(REGIONS, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("regions_v43", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def choose(manifest, cfg, limit=None):
    """Keep train and val rows of the experiment classes, optionally a few per class."""
    if any(r["split"] not in {"train", "val", "test"} for r in manifest):
        raise ValueError("Unknown split")
    rows = []
    for label in cfg["classes"]:
        for split in ("train", "val"):
            found = [r for r in manifest if r["class_key"] == label and r["split"] == split]
            rows.extend(found[:limit])
    return rows


def load_predictor(folders, device):
    from food_assistant.v41.segmentation import GroundedMasks

    grounded = GroundedMasks(*folders, device=device)

    def predictor(image):
        return grounded.predict(
            image, CONFIG["prompt"], CONFIG["box_threshold"], CONFIG["text_threshold"]
        )

    return predictor


def main():
    source, temp = Path("/kaggle/input"), Path("/kaggle/temp")
    archives = list(source.rglob("payload.zip"))
    if archives:
        root = temp / "payload"
        with zipfile.ZipFile(archives[0]) as archive:
            archive.extractall(root)
    else:
        (mounted,) = [
            p.parent
            for p in source.rglob("package.json")
            if (p.parent / "configs/v43/training.json").is_file()
        ]
        # The mount is read-only, while training links the raw images into this folder.
        root = Path(shutil.copytree(mounted, temp / "payload"))
    sys.path.insert(0, str(root / "src"))
    (classes,) = source.rglob("meta/classes.txt")
    raw = classes.parent.parent
    manifest = json.loads((root / "data/release/manifest.json").read_text(encoding="utf-8"))
    regions = load_regions(temp / "regions")
    (weights,) = source.rglob("efficientnet_b0_rwightman-7f5810bc.pth")
    if sha256(weights) != CNN_SHA:
        raise ValueError("Unexpected EfficientNet weights")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6"], check=True
    )
    from huggingface_hub import snapshot_download

    folders = []
    for name, (revision, expected) in SOURCES.items():
        folder = snapshot_download(
            name, revision=revision, allow_patterns=["*.json", "*.txt", "model.safetensors"]
        )
        if sha256(Path(folder) / "model.safetensors") != expected:
            raise ValueError(f"Unexpected weights: {name}")
        folders.append(folder)
    predictor = load_predictor(folders, "cuda")
    # A tiny complete pass first, so mistakes surface before the long run.
    tiny = {**CONFIG, "epochs": 1, "seeds": [42]}
    shared = (regions, weights, "cuda")
    rows = choose(manifest, CONFIG, 2)
    experiment(rows, raw, temp / "smoke", temp / "smoke-cache", tiny, predictor, *shared)
    rows = choose(manifest, CONFIG)
    work = Path("/kaggle/working/regions")
    experiment(rows, raw, work, temp / "cache", CONFIG, predictor, *shared)


if __name__ == "__main__":
    main()
