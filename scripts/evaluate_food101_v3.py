"""Freeze and evaluate the three sealed Food-101 V3 candidates without modifying them."""

import argparse
import csv
import hashlib
import json
import math
import platform
import tempfile
import time
from collections import Counter
from importlib.metadata import version
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from threadpoolctl import threadpool_limits

from food_assistant.data_pipeline.atomic import resource_lock
from food_assistant.ml.metrics import compute_metrics, plt
from food_assistant.services.model_registry import Release

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/splits/v3"
MODELS = ROOT / "artifacts/models/food101_v3"
REPORTS = ROOT / "artifacts/reports/food101_v3/evaluation"
COUNTS = {"train": 68166, "val": 7574, "test": 25250}
NAMES = {"efficientnet_b0", "resnet18", "hog_svm"}
FILES = ("dataset_manifest.csv", "labels.json", "dataset_metadata.json", "test.csv")
PINNED_MANIFEST = "f135b5492bc3767a5f18268838de67a5535004f8d361c3a659ff9946d4f9f3c4"
PINNED_LABELS = "36644eecc29c8561db2315fd075fea64c84e9af1cadcc318298bbacf7b97799e"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_json(path):
    return Path(path).read_text(encoding="utf-8")


def read_json(path):
    return json.loads(load_json(path))


def write_json(path, value, mode="w"):
    with path.open(mode, encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def rows_from(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def dataset_contract(raw):
    files = {name: digest(MANIFEST / name) for name in FILES}
    if files["dataset_manifest.csv"] != PINNED_MANIFEST or files["labels.json"] != PINNED_LABELS:
        raise ValueError("Unexpected Food-101 V3 manifest or labels")
    labels = read_json(MANIFEST / "labels.json")
    ordered = labels["labels"]
    keys = [entry["class_key"] for entry in ordered]
    rows = rows_from(MANIFEST / "dataset_manifest.csv")
    if (
        labels["dataset_version"] != "v3"
        or [entry["class_id"] for entry in ordered] != list(range(101))
        or len(set(keys)) != 101
        or Counter(row["split"] for row in rows) != COUNTS
        or any(
            len({row[field] for row in rows}) != len(rows)
            for field in ("image_id", "relative_path", "checksum")
        )
        or keys != load_json(raw / "meta/classes.txt").splitlines()
    ):
        raise ValueError("Invalid V3 mapping, counts, or manifest isolation")
    for row in rows:
        target = int(row["class_id"])
        if (
            row["dataset_version"] != "v3"
            or not 0 <= target < 101
            or row["class_key"] != keys[target]
            or not row["image_id"].startswith(keys[target] + "/")
            or row["relative_path"] != f"images/{row['image_id']}.jpg"
        ):
            raise ValueError(f"Invalid V3 row: {row['image_id']}")
    test = [row for row in rows if row["split"] == "test"]
    if (
        test != rows_from(MANIFEST / "test.csv")
        or [row["image_id"] for row in test] != load_json(raw / "meta/test.txt").splitlines()
    ):
        raise ValueError("Test differs from the official Food-101 order")
    return files, labels, rows


def inspect_candidate(directory, labels):
    directory = directory.resolve()
    if not directory.is_relative_to(MODELS.resolve()):
        raise ValueError("Candidate must be inside the V3 model directory")
    seal = read_json(directory / "checksum.sha256")
    model = read_json(directory / "model_config.json")
    name = model["model_name"]
    weights = "model.joblib" if name == "hog_svm" else "model.pth"
    required = {
        "model_config.json",
        "labels.json",
        "class_to_idx.json",
        "idx_to_class.json",
        "preprocessing.json",
        "train_config.yaml",
        "training_history.csv",
        "metrics_val.json",
        weights,
    }
    if not required <= seal.keys() or any(
        Path(file).name != file
        or not (directory / file).resolve().is_relative_to(directory)
        or digest(directory / file) != hashed
        for file, hashed in seal.items()
    ):
        raise ValueError(f"Invalid or incomplete candidate seal: {directory}")
    mapping = {row["class_key"]: row["class_id"] for row in labels["labels"]}
    if (
        name not in NAMES
        or directory.parent.name != name
        or model["run_id"] != directory.name
        or model["trained"] is not True
        or model["smoke_only"] is not False
        or model["dataset_version"] != "v3"
        or model["num_classes"] != 101
        or model["manifest_sha256"] != PINNED_MANIFEST
        or (model["training_samples"], model["validation_samples"]) != (68166, 7574)
        or read_json(directory / "labels.json") != labels
        or read_json(directory / "class_to_idx.json") != mapping
        or read_json(directory / "idx_to_class.json") != {str(v): k for k, v in mapping.items()}
    ):
        raise ValueError(f"Candidate is not bound to the full V3 contract: {directory}")
    metrics = read_json(directory / "metrics_val.json")
    history = rows_from(directory / "training_history.csv")
    best = max(history, key=lambda line: float(line["val_macro_f1"]))
    if (
        metrics["sample_count"] != COUNTS["val"]
        or not 0 <= metrics["macro_f1"] <= 1
        or not math.isclose(metrics["macro_f1"], float(best["val_macro_f1"]), abs_tol=1e-12)
    ):
        raise ValueError("Validation metric does not match the best saved history entry")
    return {
        "model": name,
        "run_id": model["run_id"],
        "path": directory.relative_to(ROOT).as_posix(),
        "weights_bytes": (directory / weights).stat().st_size,
        "seal_sha256": digest(directory / "checksum.sha256"),
        "sealed_files": seal,
        "validation": metrics,
        "best_history": best,
        "final_history": history[-1],
        "history_rows": len(history),
    }


def evaluator_sources():
    paths = [
        Path(__file__),
        ROOT / "src/food_assistant/services/model_registry.py",
        *(
            ROOT / "src/food_assistant/ml" / p
            for p in (
                "model_factory.py",
                "transforms.py",
                "hog_features.py",
                "metrics.py",
            )
        ),
    ]
    return {path.relative_to(ROOT).as_posix(): digest(path) for path in paths}


def evaluation_design():
    return {
        "device": "cpu",
        "batch_size": 1,
        "torch_threads": 2,
        "native_threads": 2,
        "warmup_count": 5,
        "top_k": 3,
        "latency_scope": "Release.predict on decoded RGB, including preprocessing and top-3",
        "latency_excludes": "cold load, file read, SHA-256, EXIF transpose and RGB decode",
        "image_integrity": "SHA-256 of every evaluated image before prediction",
    }


def runtime_versions():
    values = {
        package: version(package)
        for package in (
            "numpy",
            "Pillow",
            "scikit-learn",
            "scikit-image",
            "torch",
            "torchvision",
            "joblib",
            "matplotlib",
            "threadpoolctl",
        )
    }
    return {"python": platform.python_version(), "opencv": cv2.__version__, **values}


def freeze(path, candidates, files, labels):
    candidates = sorted(
        (inspect_candidate(directory, labels) for directory in candidates),
        key=lambda candidate: -candidate["validation"]["macro_f1"],
    )
    if len(candidates) != 3 or {c["model"] for c in candidates} != NAMES:
        raise ValueError("Freeze exactly one formal candidate per model")
    if math.isclose(
        candidates[0]["validation"]["macro_f1"],
        candidates[1]["validation"]["macro_f1"],
        rel_tol=0,
        abs_tol=1e-12,
    ):
        raise ValueError(
            "Validation tie requires a fixed validation latency benchmark before freeze"
        )
    write_json(
        path,
        {
            "schema": 1,
            "dataset": "Food-101 V3",
            "counts": COUNTS,
            "manifest_files": files,
            "selection": "highest saved validation Macro-F1; validation latency if tied",
            "preferred_model": candidates[0]["model"],
            "evaluation": evaluation_design(),
            "runtime": runtime_versions(),
            "sources": evaluator_sources(),
            "candidates": candidates,
        },
        mode="x",
    )


def checked_image(raw, row):
    path = (raw / row["relative_path"]).resolve()
    if not path.is_relative_to(raw):
        raise ValueError(f"Image escapes raw root: {row['image_id']}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["checksum"]:
        raise ValueError(f"Raw checksum mismatch: {row['image_id']}")
    with Image.open(BytesIO(data)) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def write_csv(path, headings, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headings)
        writer.writerows(rows)


def evaluate(directory, candidate, raw, rows, warmup, labels, frozen_hash, smoke):
    release = Release(ROOT / candidate["path"], "cpu")
    with threadpool_limits(limits=2):
        for row in warmup:
            release.predict(checked_image(raw, row), 3)
        truth, predicted, top3, timings = [], [], [], []
        with (directory / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "image_id",
                    "true_id",
                    "true_key",
                    "top1_id",
                    "top2_id",
                    "top3_id",
                    "top1_key",
                    "top2_key",
                    "top3_key",
                    "score1",
                    "score2",
                    "score3",
                    "latency_ms",
                ]
            )
            for index, row in enumerate(rows, 1):
                image = checked_image(raw, row)
                start = time.perf_counter_ns()
                result = release.predict(image, 3)
                ms = (time.perf_counter_ns() - start) / 1e6
                ids = [p.class_id for p in result]
                if len(set(ids)) != 3 or any(
                    not 0 <= p.class_id < 101
                    or p.class_key != labels[p.class_id]["class_key"]
                    or not math.isfinite(p.score)
                    for p in result
                ):
                    raise ValueError(f"Invalid prediction for {row['image_id']}")
                target = int(row["class_id"])
                truth.append(target)
                predicted.append(ids[0])
                top3.append(target in ids)
                timings.append(ms)
                writer.writerow(
                    [
                        row["image_id"],
                        target,
                        row["class_key"],
                        *ids,
                        *(p.class_key for p in result),
                        *(p.score for p in result),
                        ms,
                    ]
                )
                if index % 500 == 0 or index == len(rows):
                    print(f"{candidate['model']}: {index}/{len(rows)}", flush=True)
    metrics = compute_metrics(truth, predicted, 101)
    metrics.update(
        model=candidate["model"],
        run_id=candidate["run_id"],
        protocol_sha256=frozen_hash,
        split="validation_preflight" if smoke else "test",
        top3_accuracy=float(np.mean(top3)),
        mean_ms=float(np.mean(timings)),
        p50_ms=float(np.percentile(timings, 50)),
        p95_ms=float(np.percentile(timings, 95)),
        weights_bytes=candidate["weights_bytes"],
        weights_mib=candidate["weights_bytes"] / 2**20,
        validation_macro_f1=candidate["validation"]["macro_f1"],
        hardware=platform.platform(),
        **evaluation_design(),
    )
    write_json(directory / "metrics.json", metrics)
    keys = [row["class_key"] for row in labels]
    precision, recall, f1, support = precision_recall_fscore_support(
        truth,
        predicted,
        labels=range(101),
        zero_division=0,
    )
    write_csv(
        directory / "per_class_metrics.csv",
        ["class_id", "class_key", "precision", "recall", "f1", "support"],
        zip(range(101), keys, precision, recall, f1, support),
    )
    matrix = confusion_matrix(truth, predicted, labels=range(101))
    write_csv(
        directory / "confusion_matrix.csv",
        ["true/predicted", *keys],
        ([key, *row] for key, row in zip(keys, matrix)),
    )
    fig, ax = plt.subplots(figsize=(10, 9))
    fig.colorbar(ax.imshow(matrix, cmap="Blues"), ax=ax)
    ax.set(xlabel="Predicted class ID", ylabel="True class ID", title=candidate["model"])
    fig.savefig(directory / "confusion_matrix.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    write_json(
        directory / "complete.json",
        {path.name: digest(path) for path in sorted(directory.iterdir())},
    )


def summarize(output, metrics, preferred, smoke):
    columns = (
        "model",
        "run_id",
        "validation_macro_f1",
        "top1_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "top3_accuracy",
        "mean_ms",
        "p50_ms",
        "p95_ms",
        "weights_bytes",
        "weights_mib",
        "sample_count",
    )
    write_csv(
        output / "comparison.csv", columns, ([row[key] for key in columns] for row in metrics)
    )
    lines = [
        "# Food-101 V3 evaluation",
        "",
        "Validation preflight only." if smoke else "Official test, 25,250 images per model.",
        f"Model selected before test by validation Macro-F1: **{preferred}**.",
        "Latency measured on CPU, batch 1, after five validation warmups.",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in metrics:
        lines.append(
            "| "
            + " | ".join(
                f"{row[k]:.4f}" if isinstance(row[k], float) else str(row[k]) for k in columns
            )
            + " |"
        )
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    fig, (ax, latency) = plt.subplots(1, 2, figsize=(11, 5))
    pos = np.arange(len(metrics))
    names = [row["model"] for row in metrics]
    for i, (key, label) in enumerate(
        (
            ("top1_accuracy", "Accuracy"),
            ("macro_f1", "Macro-F1"),
            ("top3_accuracy", "Top-3"),
        )
    ):
        ax.bar(pos + (i - 1) * 0.25, [row[key] for row in metrics], width=0.25, label=label)
    ax.set(xticks=pos, xticklabels=names, ylim=(0, 1), ylabel="Score")
    ax.legend()
    latency.bar(names, [row["p95_ms"] for row in metrics])
    latency.set_ylabel("p95 CPU latency (ms)")
    fig.suptitle("Validation preflight" if smoke else "Food-101 V3 official Test")
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)


def run(protocol, raw, output, files, labels, rows, smoke):
    frozen = read_json(protocol)
    if (
        frozen["schema"] != 1
        or frozen["manifest_files"] != files
        or frozen["counts"] != COUNTS
        or frozen["sources"] != evaluator_sources()
        or frozen["runtime"] != runtime_versions()
        or frozen["evaluation"] != evaluation_design()
    ):
        raise ValueError("Manifest, evaluator, or runtime differs from the frozen protocol")
    candidates = frozen["candidates"]
    if (
        len(candidates) != 3
        or {item["model"] for item in candidates} != NAMES
        or frozen["preferred_model"]
        != max(candidates, key=lambda c: c["validation"]["macro_f1"])["model"]
    ):
        raise ValueError("Invalid frozen candidate list or selection")
    for candidate in candidates:
        if inspect_candidate(ROOT / candidate["path"], labels) != candidate:
            raise ValueError(f"Candidate changed after freeze: {candidate['model']}")
    validation = [row for row in rows if row["split"] == "val"]
    warmup = validation[:5]
    if smoke:
        by_class = {}
        for row in validation[5:]:
            by_class.setdefault(int(row["class_id"]), row)
        selected = [by_class[index] for index in range(0, 101, 9)]
    else:
        selected = [row for row in rows if row["split"] == "test"]
    frozen_hash = digest(protocol)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    with resource_lock(output, 0):
        output.mkdir(parents=True, exist_ok=True)
        marker = output / "run.json"
        identity = {
            "protocol_sha256": frozen_hash,
            "preflight": smoke,
            "sample_count": len(selected),
            "hardware": platform.platform(),
        }
        if marker.exists():
            if read_json(marker) != identity:
                raise ValueError("Output already belongs to a different evaluation")
        else:
            if any(output.iterdir()):
                raise ValueError("Refusing to use a nonempty output without run metadata")
            write_json(marker, identity, mode="x")
        metrics = []
        for candidate in candidates:
            target = output / candidate["model"]
            if not target.exists():
                with tempfile.TemporaryDirectory(dir=output, prefix=".candidate-") as staging:
                    result = Path(staging) / "result"
                    result.mkdir()
                    evaluate(
                        result,
                        candidate,
                        raw,
                        selected,
                        warmup,
                        labels["labels"],
                        frozen_hash,
                        smoke,
                    )
                    result.rename(target)
            seal = read_json(target / "complete.json")
            if not seal or any(
                Path(name).name != name or digest(target / name) != expected
                for name, expected in seal.items()
            ):
                raise ValueError(f"Damaged completed result: {target}")
            result = read_json(target / "metrics.json")
            if result["protocol_sha256"] != frozen_hash or result["sample_count"] != len(selected):
                raise ValueError(f"Completed result is incompatible: {target}")
            metrics.append(result)
        summarize(output, metrics, frozen["preferred_model"], smoke)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "preflight", "test"))
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--candidates", type=Path, nargs=3)
    args = parser.parse_args()
    raw = args.raw_root.resolve(strict=True)
    protocol = args.protocol.resolve()
    if not protocol.is_relative_to(REPORTS.resolve()):
        parser.error("protocol must be inside the dedicated V3 evaluation directory")
    files, labels, rows = dataset_contract(raw)
    if args.action == "freeze":
        if not args.candidates:
            parser.error("freeze requires --candidates")
        protocol.parent.mkdir(parents=True, exist_ok=True)
        freeze(protocol, args.candidates, files, labels)
    else:
        if not args.output or not args.output.resolve().is_relative_to(REPORTS.resolve()):
            parser.error("output must be inside the dedicated V3 evaluation directory")
        run(protocol, raw, args.output.resolve(), files, labels, rows, args.action == "preflight")


if __name__ == "__main__":
    main()
