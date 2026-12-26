"""Score the frozen v4.3 model: rehearse on val, then score Test exactly once."""

import argparse
import csv
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from food_assistant.data_pipeline.atomic import atomic_write_json, resource_lock
from food_assistant.ml.metrics import compute_metrics
from food_assistant.ml.model_factory import create_model
from food_assistant.ml.train_utils import load_verified_torch_checkpoint
from food_assistant.v41.inventory import digest
from food_assistant.v41.training import Samples

THREADS = 12
BATCH = 64


def wilson(correct, total, z=1.96):
    """Return the 95% Wilson interval of a proportion."""
    p = correct / total
    middle = p + z * z / (2 * total)
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return [(middle - spread) / (1 + z * z / total), (middle + spread) / (1 + z * z / total)]


def prepare(cfg, split):
    """Verify the release, the model and every image of the split; return rows and run config."""
    release, run = Path(cfg["release"]), Path(cfg["run"])
    if digest(release / "manifest.json") != cfg["manifest_sha256"]:
        raise ValueError("Release changed")
    if digest(run / "run/best.pth") != cfg["best_sha256"]:
        raise ValueError("Model differs from the frozen selection")
    model_cfg = json.loads((run / "run/config.json").read_text(encoding="utf-8"))
    if model_cfg["smoke"] or model_cfg["split_manifest_sha256"] != cfg["manifest_sha256"]:
        raise ValueError("Model was not trained on this release")
    manifest = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    rows = [r for r in manifest if r["split"] == split]
    if digest(run / "trainval.csv") != model_cfg["frozen_manifest"]:
        raise ValueError("Training rows changed")
    with (run / "trainval.csv").open(encoding="utf-8", newline="") as stream:
        used = list(csv.DictReader(stream))
    if split == "test":
        for field in ("image_id", "checksum", "pixel_hash", "duplicate_group_id"):
            if {r[field] for r in used if r[field]} & {r[field] for r in rows if r[field]}:
                raise ValueError(f"Test overlaps training rows: {field}")
    labels, raw = model_cfg["labels"], Path(cfg["raw"])
    if {int(r["class_id"]) for r in rows} != set(range(len(labels))) or any(
        labels[int(r["class_id"])] != r["image_id"].split("/")[0] for r in rows
    ):
        raise ValueError("Class mapping")
    with ThreadPoolExecutor(THREADS) as executor:
        if not all(executor.map(lambda r: digest(raw / r["relative_path"]) == r["checksum"], rows)):
            raise ValueError("Image integrity")
    return rows, dict(model_cfg, raw=str(raw))


def predict(rows, model_cfg, checkpoint):
    """Return the five most likely classes and the top probability for each row."""
    model = create_model(model_cfg["model"], len(model_cfg["labels"]), pretrained=False)
    model.load_state_dict(load_verified_torch_checkpoint(checkpoint)["model"])
    model.eval()
    samples = Samples(rows, model_cfg, False)
    top, confidence = [], []
    with ThreadPoolExecutor(THREADS) as executor, torch.inference_mode():
        for start in range(0, len(rows), BATCH):
            indexes = range(start, min(start + BATCH, len(rows)))
            images = torch.stack([item[0] for item in executor.map(samples.__getitem__, indexes)])
            logits = model(images)
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite logits")
            values, classes = logits.softmax(1).topk(min(5, logits.shape[1]))
            top.extend(classes.tolist())
            confidence.extend(values[:, 0].tolist())
            if start // BATCH % 50 == 0:
                print(f"{start + len(indexes)}/{len(rows)}", flush=True)
    return top, confidence


def summarize(rows, top, labels):
    """Compute overall and per-class results from the ranked predictions."""
    truth = [int(r["class_id"]) for r in rows]
    predicted = [t[0] for t in top]
    matrix = confusion_matrix(truth, predicted, labels=list(range(len(labels))))
    hits = matrix.diagonal()
    recall = hits / np.maximum(matrix.sum(1), 1)
    precision = hits / np.maximum(matrix.sum(0), 1)
    f1 = 2 * hits / np.maximum(matrix.sum(0) + matrix.sum(1), 1)
    return dict(
        **compute_metrics(truth, predicted, len(labels)),
        top5_accuracy=float(np.mean([t in ranked for t, ranked in zip(truth, top)])),
        top1_interval_95=wilson(int(hits.sum()), len(rows)),
        per_class={
            name: dict(
                precision=float(precision[i]),
                recall=float(recall[i]),
                f1=float(f1[i]),
                images=int(matrix[i].sum()),
            )
            for i, name in enumerate(labels)
        },
        confusion_matrix=matrix.tolist(),
    )


def score(cfg, split):
    """Run the rehearsal or the single Test scoring and store its evidence."""
    if split not in {"val", "test"}:
        raise ValueError("Unknown split")
    output = Path(cfg["output"])
    output.mkdir(parents=True, exist_ok=True)
    binding = dict(cfg, script_sha256=digest(Path(__file__)))
    result_path, attempt = output / f"{split}_metrics.json", output / "test_attempt.json"
    with resource_lock(output / "scoring"):
        if (output / "test_metrics.json").exists():
            raise FileExistsError("Test was already scored; it must not be scored again")
        if split == "test":
            rehearsal = json.loads((output / "val_metrics.json").read_text(encoding="utf-8"))
            if rehearsal["binding"] != binding:
                raise ValueError("Rehearse this exact script and model first")
            if attempt.exists():
                # An interrupted attempt revealed no score, so only an identical one may finish.
                if json.loads(attempt.read_text(encoding="utf-8"))["binding"] != binding:
                    raise ValueError("Another Test attempt was already started")
        rows, model_cfg = prepare(cfg, split)
        if split == "test" and not attempt.exists():
            atomic_write_json(attempt, dict(binding=binding, images=len(rows)))
        run = Path(cfg["run"]) / "run"
        top, confidence = predict(rows, model_cfg, run / "best.pth")
        result = summarize(rows, top, model_cfg["labels"])
        if split == "val":
            expected = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
            for key in ("top1_accuracy", "macro_f1"):
                if abs(result[key] - expected[key]) > cfg["rehearsal_tolerance"]:
                    raise ValueError(f"Rehearsal {key} {result[key]} != {expected[key]}")
        labels = model_cfg["labels"]
        predictions = output / f"{split}_predictions.csv"
        with predictions.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["image_id", "truth", "predicted", "confidence", "top5"])
            for row, ranked, value in zip(rows, top, confidence):
                writer.writerow(
                    [
                        row["image_id"],
                        labels[int(row["class_id"])],
                        labels[ranked[0]],
                        f"{value:.6f}",
                        "|".join(labels[i] for i in ranked),
                    ]
                )
        atomic_write_json(
            result_path,
            dict(
                split=split,
                binding=binding,
                torch=torch.__version__,
                predictions_sha256=digest(predictions),
                **result,
            ),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["val", "test"])
    parser.add_argument("--config", type=Path, default=Path("configs/v43/final_test.json"))
    options = parser.parse_args()
    report = score(json.loads(options.config.read_text(encoding="utf-8")), options.split)
    hidden = {"per_class", "confusion_matrix"}
    print(json.dumps({k: v for k, v in report.items() if k not in hidden}, indent=2))
