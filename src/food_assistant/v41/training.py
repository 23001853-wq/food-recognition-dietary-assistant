"""Shared V4.1 classification runner using existing model and artifact contracts."""

import csv
import hashlib
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Dataset

from food_assistant.data_pipeline.atomic import atomic_write_json, resource_lock
from food_assistant.ml.metrics import compute_metrics
from food_assistant.ml.model_factory import create_model
from food_assistant.ml.train_utils import load_verified_torch_checkpoint, save_checkpoint
from food_assistant.ml.transforms import build_transform

from .inventory import canonical, digest
from .masks import extract

HASH_THREADS = 16


def cosine_lr(base, step, total):
    """Decay from the base rate towards zero without any state to save or resume."""
    return base * 0.5 * (1 + math.cos(math.pi * step / total))


class Samples(Dataset):
    """Load checksum-bound images and only predicted masks with shared fallback policy."""

    def __init__(self, rows, cfg, train):
        self.rows, self.cfg = rows, cfg
        self.transform = build_transform(cfg["preprocessing"], train)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = canonical((Path(self.cfg["raw"]) / row["relative_path"]).read_bytes())
        mask = None
        if row.get("mask_path"):
            with Image.open(row["mask_path"]) as source:
                mask = np.asarray(source).copy()
        image, _, status = extract(image, mask, self.cfg["region"])
        return self.transform(image), int(row["class_id"]), status


def _pools(cfg, root, rows):
    """Return allowed and Test IDs from Food-101 metadata or an explicitly bound release."""
    if not cfg.get("split_manifest"):
        return (
            set((root / "meta/train.txt").read_text().splitlines()),
            set((root / "meta/test.txt").read_text().splitlines()),
        )
    release = Path(cfg["split_manifest"])
    if digest(release) != cfg["split_manifest_sha256"]:
        raise ValueError("Split manifest changed")
    splits = {r["image_id"]: r["split"] for r in json.loads(release.read_text(encoding="utf-8"))}
    protected = {i for i, split in splits.items() if split == "test"}
    if any(
        r["image_id"] not in protected and splits.get(r["image_id"]) != r["split"] for r in rows
    ):
        raise ValueError("Split differs from release")
    return splits.keys() - protected, protected


def validate(cfg):
    """Bind every input byte and reject Test membership, leakage and unverified masks."""
    with Path(cfg["manifest"]).open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows or set(r["split"] for r in rows) != {"train", "val"}:
        raise ValueError("Train and val only")
    for field in ("image_id", "checksum", "pixel_hash", "duplicate_group_id", "source_group_id"):
        partitions = {}
        for row in rows:
            if not row.get(field):
                continue
            if row[field] in partitions and partitions[row[field]] != row["split"]:
                raise ValueError("Cross partition leakage")
            partitions[row[field]] = row["split"]
    if len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate ID")
    root = Path(cfg["raw"]).resolve()
    whitelist, protected = _pools(cfg, root, rows)
    pending = []
    for row in rows:
        path = (root / row["relative_path"]).resolve()
        key = row["image_id"]
        if key not in whitelist or key in protected or path != root / "images" / f"{key}.jpg":
            raise ValueError("Outside official training pool")
        if not path.is_relative_to(root):
            raise ValueError("Image integrity")
        pending.append((path, row["checksum"]))
        if (
            not 0 <= int(row["class_id"]) < len(cfg["labels"])
            or cfg["labels"][int(row["class_id"])] != key.split("/")[0]
        ):
            raise ValueError("Class mapping")
        if row.get("mask_path") and (
            row.get("mask_source") != "predicted"
            or digest(Path(row["mask_path"])) != row.get("mask_checksum")
        ):
            raise ValueError("Predicted mask integrity")
    with ThreadPoolExecutor(HASH_THREADS) as executor:
        if not all(executor.map(lambda item: digest(item[0]) == item[1], pending)):
            raise ValueError("Image integrity")
    binding = {k: v for k, v in cfg.items() if k not in {"epochs", "output"}}
    if cfg.get("schedule"):
        binding["epochs"] = cfg["epochs"]
    binding["manifest_hash"] = digest(Path(cfg["manifest"]))
    binding["source"] = digest(Path(__file__))
    return rows, hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()


def _model(cfg, pretrained=False):
    return create_model(
        cfg["model"], len(cfg["labels"]), pretrained=pretrained, **cfg.get("weights", {})
    )


def export(output: Path) -> Path:
    """Reload the best model and automatically produce a checksummed inference package."""
    cfg = json.loads((output / "config.json").read_text())
    state = load_verified_torch_checkpoint(output / "best.pth")
    model = _model(cfg).eval()
    model.load_state_dict(state["model"])
    side = cfg["preprocessing"]["crop"]
    with torch.inference_mode():
        logits = model(torch.zeros(1, 3, side, side))
    if not torch.isfinite(logits).all() or logits.shape != (1, len(cfg["labels"])):
        raise ValueError("Export reload failed")
    atomic_write_json(
        output / "export.json",
        dict(
            smoke_only=cfg["smoke"],
            production_eligible=False,
            shape=list(logits.shape),
            class_mapping=cfg["labels"],
            preprocessing=cfg["preprocessing"],
            region=cfg["region"],
            selection="validation_macro_f1",
            checksums={
                p.name: digest(p)
                for p in output.iterdir()
                if p.is_file() and p.name != "export.json"
            },
        ),
    )
    return output


def run(cfg: dict, resume: bool = False) -> Path:
    """Train, validate, resume strictly compatible state and export without a mode switch."""
    rows, binding = validate(cfg)
    if not cfg["smoke"] and (
        not Path("/kaggle/working").is_dir()
        or cfg["device"] != "cuda"
        or not torch.cuda.is_available()
        or cfg.get("frozen_manifest") != digest(Path(cfg["manifest"]))
        or any(r.get("decision_status") == "AI_REVIEWED_PROVISIONAL" for r in rows)
    ):
        raise ValueError("Formal training requires frozen manifest and Kaggle GPU")
    if cfg["epochs"] < 1 or cfg["patience"] < 1:
        raise ValueError("Invalid budget")
    schedule, smoothing = cfg.get("schedule"), cfg.get("label_smoothing", 0.0)
    if schedule not in {None, "cosine"} or not 0 <= smoothing < 1:
        raise ValueError("Unsupported optimization settings")
    output = Path(cfg["output"])
    if output.exists() and not resume:
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=resume)
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    device = torch.device(cfg["device"])
    model = _model(cfg, cfg.get("pretrained", False) and not resume).to(device)
    if cfg.get("linear_probe"):
        model.requires_grad_(False)
        head = model.fc if hasattr(model, "fc") else model.classifier[-1]
        head.requires_grad_(True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"])
    scaler = torch.amp.GradScaler(device.type, enabled=cfg["amp"] and device.type == "cuda")
    history = []
    best = -1.0
    stale = 0
    start = 0
    loaders = {
        split: DataLoader(
            Samples([r for r in rows if r["split"] == split], cfg, split == "train"),
            batch_size=cfg["batch"],
            shuffle=split == "train",
            num_workers=cfg["workers"],
        )
        for split in ("train", "val")
    }
    with resource_lock(output):
        if resume:
            state = load_verified_torch_checkpoint(output / "last.pth")
            if state["binding"] != binding:
                raise ValueError("Resume binding mismatch")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
            torch.set_rng_state(state["rng"])
            random.setstate(state["python_rng"])
            if device.type == "cuda" and state["cuda_rng"]:
                torch.cuda.set_rng_state_all(state["cuda_rng"])
            history, best, stale, start = (
                state["history"],
                state["best"],
                state["stale"],
                state["epoch"],
            )
        atomic_write_json(output / "config.json", cfg)
        for epoch in range(start, cfg["epochs"]):
            if stale >= cfg["patience"]:
                break
            started = time.monotonic()
            totals = {}
            truth = []
            predicted = []
            fallback = {}
            for split, loader in loaders.items():
                model.train(split == "train")
                if cfg.get("linear_probe"):
                    model.eval()
                    head.train(split == "train")
                loss_sum = 0.0
                for step, (images, labels, status) in enumerate(loader):
                    if split == "train" and schedule == "cosine":
                        steps = len(loader)
                        for group in optimizer.param_groups:
                            group["lr"] = cosine_lr(
                                cfg["lr"], epoch * steps + step, cfg["epochs"] * steps
                            )
                    images, labels = images.to(device), labels.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    with (
                        torch.set_grad_enabled(split == "train"),
                        torch.autocast(device.type, enabled=cfg["amp"] and device.type == "cuda"),
                    ):
                        logits = model(images)
                        loss = torch.nn.functional.cross_entropy(
                            logits, labels, label_smoothing=smoothing if split == "train" else 0.0
                        )
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite loss")
                    if split == "train":
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        truth.extend(labels.tolist())
                        predicted.extend(logits.argmax(1).tolist())
                    loss_sum += loss.item() * len(images)
                    for value in status:
                        fallback[value] = fallback.get(value, 0) + 1
                totals[split + "_loss"] = loss_sum / len(loader.dataset)
            metrics = compute_metrics(truth, predicted, len(cfg["labels"]))
            print(cfg["model"], epoch + 1, totals, metrics, flush=True)
            history.append(
                dict(epoch=epoch + 1, seconds=time.monotonic() - started, **totals, **metrics)
            )
            improved = metrics["macro_f1"] > best
            best = max(best, metrics["macro_f1"])
            stale = 0 if improved else stale + 1
            payload = dict(
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                scaler=scaler.state_dict(),
                rng=torch.get_rng_state(),
                python_rng=random.getstate(),
                cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                history=history,
                binding=binding,
                epoch=epoch + 1,
                best=best,
                stale=stale,
            )
            save_checkpoint(payload, output / "last.pth")
            if improved:
                save_checkpoint(
                    dict(model=model.state_dict(), binding=binding), output / "best.pth"
                )
                atomic_write_json(
                    output / "metrics.json",
                    dict(
                        **metrics,
                        fallback=fallback,
                        confusion_matrix=confusion_matrix(
                            truth, predicted, labels=list(range(len(cfg["labels"])))
                        ).tolist(),
                    ),
                )
            atomic_write_json(output / "history.json", history)
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots()
        for key in ("train_loss", "val_loss"):
            axis.plot([r["epoch"] for r in history], [r[key] for r in history], label=key)
        axis.legend()
        figure.savefig(output / "learning_curve.png")
        plt.close(figure)
        return export(output)
