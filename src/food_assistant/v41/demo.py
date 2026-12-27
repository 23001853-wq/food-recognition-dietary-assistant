"""Read-only prediction helpers for local RGB development exports."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

from food_assistant.config import PROJECT_ROOT
from food_assistant.ml.model_factory import create_model
from food_assistant.ml.train_utils import load_verified_torch_checkpoint
from food_assistant.ml.transforms import build_transform
from food_assistant.nutrition.catalog import identity, profile_notes, validate_reference
from food_assistant.v41.inventory import digest
from food_assistant.v41.masks import extract

DEFAULT_EXPORT = PROJECT_ROOT / "artifacts/reports/v41/deadline/efficientnet_b0"
NUTRITION = PROJECT_ROOT / "data/nutrition"
METADATA = PROJECT_ROOT / "data/raw/food-101/meta"
TOP_K = 3


def _records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def references(folder: Path = NUTRITION) -> dict:
    """Match reviewed default recipes to exact source IDs and versions."""
    profiles = {
        identity(row): row
        for row in _records(folder / "source_catalog.csv")
        if row["reviewed"] == "true"
    }
    selected = {}
    for mapping in _records(folder / "curated_mapping.csv"):
        if mapping["is_default"] != "true" or identity(mapping) not in profiles:
            continue
        row = profiles[identity(mapping)]
        validate_reference(row)
        if mapping["dataset_key"] in selected:
            raise ValueError("Ambiguous default recipe")
        selected[mapping["dataset_key"]] = {
            **row,
            "note": profile_notes(SimpleNamespace(**row)).get("match_note"),
        }
    return selected


def examples(cfg: dict, metadata: Path = METADATA) -> dict[str, Path]:
    """Choose one deterministic, checksum-bound validation example per supported class."""
    allowed = set((metadata / "train.txt").read_text().splitlines())
    allowed.difference_update((metadata / "test.txt").read_text().splitlines())
    root = (PROJECT_ROOT / cfg["raw"]).resolve()
    samples = {}
    for row in _records(PROJECT_ROOT / cfg["manifest"]):
        if row["split"] != "val" or row["image_id"] not in allowed:
            continue
        key = cfg["labels"][int(row["class_id"])]
        if key in samples or row["image_id"].split("/")[0] != key:
            continue
        path = (root / row["relative_path"]).resolve()
        expected = root / "images" / (row["image_id"] + ".jpg")
        if path == expected and path.is_file() and digest(path) == row["checksum"]:
            samples[key] = path
    return samples


def load_demo(folder: Path = DEFAULT_EXPORT):
    """Verify the classifier, class mapping and RGB policy before loading local weights."""
    record = json.loads((folder / "export.json").read_text(encoding="utf8"))
    required = ("config.json", "best.pth", "best.pth.sha256.json")
    if any(record["checksums"].get(k) != digest(folder / k) for k in required):
        raise ValueError("Export integrity mismatch")
    cfg = json.loads((folder / "config.json").read_text(encoding="utf8"))
    labels = cfg["labels"]
    if (
        not labels
        or len(labels) != len(set(labels))
        or labels != record["class_mapping"]
        or cfg["preprocessing"] != record["preprocessing"]
        or cfg["region"] != record["region"]
        or cfg["region"]["mode"] != "rgb"
    ):
        raise ValueError("Incompatible classifier settings")
    state = load_verified_torch_checkpoint(folder / "best.pth")
    model = create_model(cfg["model"], len(labels))
    model.load_state_dict(state["model"], strict=True)
    return cfg, model.eval(), build_transform(cfg["preprocessing"], train=False)


@torch.inference_mode()
def rank(image: Image.Image, bundle, top_k: int = TOP_K) -> list[tuple[str, float]]:
    """Rank supported foods using the training export's evaluation transform."""
    cfg, model, transform = bundle
    labels = cfg["labels"]
    rgb, _, _ = extract(image, None, cfg["region"])
    logits = model(transform(rgb).unsqueeze(0))
    if top_k < 1 or logits.shape != (1, len(labels)) or not torch.isfinite(logits).all():
        raise ValueError("Invalid classifier output")
    values, ids = logits.softmax(1)[0].topk(min(top_k, len(labels)))
    return [(labels[int(i)], float(v)) for i, v in zip(ids, values, strict=True)]
