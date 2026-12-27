"""Reproducible local transfer learning demonstration on the official Train pool."""

import csv
import hashlib
import json
import os
from pathlib import Path

import torch

from food_assistant.data_pipeline.atomic import atomic_write_csv, atomic_write_json
from food_assistant.ml.transforms import preprocessing
from food_assistant.v41.auto_manifest import build
from food_assistant.v41.inventory import digest
from food_assistant.v41.manifest import audit
from food_assistant.v41.training import run


def read(path):
    """Read UTF-8 configuration or evidence."""
    return json.loads(Path(path).read_text(encoding="utf8"))


def prepare(local, cfg):
    """Isolate development IDs and select a fixed, balanced subset for the demo."""
    root = Path(local["output"])
    dest = root / cfg["base"]
    report = Path("reports/v4.1/phase_03")
    dev = set(read(report / "controls.json")["ids"] + read(report / "pixel_probe.json")["ids"])
    dev.update(i for g in read("reports/v4.1/phase_02/metrics.json")["equal_pixels"] for i in g)
    if not dest.exists():
        build(local, root / cfg["inventory"], dest, seed=local["seed"], development_ids=dev)
    proof = read(dest / "evidence.json")
    if digest(dest / "manifest.json") != proof["manifest_sha256"]:
        raise ValueError("Manifest checksum")
    rows = read(dest / "manifest.json")
    with (Path(local["v3"]) / "test.csv").open() as f:
        result = audit(rows, list(csv.DictReader(f)))
    train = [r for r in rows if r["split"] != "test"]
    if any(r["image_id"] in dev and r["split"] == "val" for r in train):
        raise ValueError("Development overlap")
    if len({r["pixel_hash"] for r in train}) != len(train):
        raise ValueError("Repeated train pixel group")
    if {r["checksum"] for r in train} & {r["checksum"] for r in rows if r["split"] == "test"}:
        raise ValueError("Known test overlap")
    print(result, flush=True)
    with Path("data/nutrition/curated_mapping.csv").open(encoding="utf8") as f:
        labels = sorted({r["dataset_key"] for r in csv.DictReader(f) if r["is_default"] == "true"})
    out = root / cfg["run"]
    out.mkdir(exist_ok=True)
    path = out / "development.csv"
    selected = []
    for idx, label in enumerate(labels):
        for split, count in cfg["per_class"].items():
            eligible = [r for r in train if r["class_key"] == label and r["split"] == split]
            eligible.sort(
                key=lambda r: hashlib.sha256(f"{local['seed']}:{r['image_id']}".encode()).digest()
            )
            if len(eligible) < count:
                raise ValueError("Insufficient examples")
            selected.extend(dict(row, class_id=idx) for row in eligible[:count])
    if path.exists():
        with path.open() as f:
            if list(csv.DictReader(f)) != [{k: str(v) for k, v in r.items()} for r in selected]:
                raise ValueError("Development split changed")
    else:
        atomic_write_csv(path, selected, list(selected[0]))
    atomic_write_json(
        out / "audit.json",
        dict(
            **result,
            development_pool=len(dev),
            class_mapping=labels,
            sample=len(selected),
            csv_sha256=digest(path),
            exclusions=proof["excluded"],
            manifest_sha256=proof["manifest_sha256"],
        ),
    )
    return path, labels


def main():
    """Run one epoch and resume automatically, keeping the best validation checkpoint."""
    cfg = read("configs/v41/demo.json")
    local = read("configs/v41/local.json")
    torch.set_num_threads(cfg["threads"])
    path, labels = prepare(local, cfg)
    weights = Path(os.environ["LOCALAPPDATA"]) / "food-assistant/pretrained"
    model = cfg["model"]
    info = read(weights / "weights_manifest.json")["weights"][model]
    out = path.parent / model
    config = dict(
        model=model,
        raw=local["raw"],
        manifest=path.as_posix(),
        labels=labels,
        output=out.as_posix(),
        smoke=True,
        device="cpu",
        linear_probe=True,
        pretrained=True,
        seed=local["seed"],
        epochs=1,
        batch=cfg["batch"],
        workers=0,
        lr=cfg["lr"],
        patience=cfg["patience"],
        amp=False,
        region=dict(mode="rgb"),
        preprocessing=dict(preprocessing(model), crop=cfg["side"], resize=cfg["resize"]),
        weights=dict(
            weights_path=str(weights / info["filename"]),
            expected_sha256=info["sha256"],
            expected_torchvision_version=info["torchvision_version"],
        ),
    )
    if not out.exists():
        run(config)
    config["epochs"] = cfg["epochs"]
    run(config, resume=True)
    print("Export:", out / "export.json")


if __name__ == "__main__":
    main()
