"""Read-only V3 table validation and bounded real DataLoader/architecture smoke on CPU."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
import yaml
from PIL import Image, ImageOps
from torch.utils.data import DataLoader

from food_assistant.data_pipeline.evidence import read_evidence_json
from food_assistant.data_pipeline.fingerprints import (
    config_fingerprint,
    published_config_fingerprint,
)
from food_assistant.data_pipeline.split_v3 import (
    _check_output_rows,
    _clean_train_rows,
    _fingerprint_v3,
    _make_rows,
    _stratified_assignment,
)
from food_assistant.ml.datasets import FIELDS, ManifestDataset
from food_assistant.ml.model_factory import create_model
from food_assistant.ml.transforms import build_transform, preprocessing


def load_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table_checks(workspace: Path) -> tuple[dict, list, dict, dict]:
    """Reconcile immutable V2/V3 tables without reading raw image bytes."""
    source, target = workspace / "data/splits/v2", workspace / "data/splits/v3"
    v2, v3 = load_csv(source / "dataset_manifest.csv"), load_csv(target / "dataset_manifest.csv")
    metadata = json.loads((target / "dataset_metadata.json").read_text(encoding="utf-8"))
    labels = json.loads((target / "labels.json").read_text(encoding="utf-8"))
    exclusions = json.loads((target / "excluded_images.json").read_text(encoding="utf-8"))
    conflicts = json.loads((target / "label_conflicts.json").read_text(encoding="utf-8"))
    classes = [x["class_key"] for x in labels["labels"]]
    config_path, classes_path = (
        workspace / "configs/food101_elt_full_v3.yaml",
        workspace / "configs/classes_full.yaml",
    )
    compatible = published_config_fingerprint(config_path, classes_path, metadata["config_hash"])
    candidates, expected_exclusions, expected_conflicts = _clean_train_rows(
        [r for r in v2 if r["split"] == "train"], [r for r in v2 if r["split"] == "test"]
    )
    assignments = _stratified_assignment(
        candidates, metadata["seed"], metadata["validation_fraction"], classes
    )
    expected = _make_rows(candidates, [r for r in v2 if r["split"] == "test"], assignments, "v3")
    row_checks = _check_output_rows(v3, classes, [r for r in v2 if r["split"] == "test"])

    def identity(row):
        return row["image_id"], row["class_id"], row["class_key"], row["checksum"]

    test2 = [identity(r) for r in v2 if r["split"] == "test"]
    test3 = [identity(r) for r in v3 if r["split"] == "test"]
    tests = {
        "class_mapping_101": [r["class_id"] for r in labels["labels"]] == list(range(101)),
        "table_reproduced": expected == v3,
        "ledger_reproduced": expected_exclusions == exclusions and expected_conflicts == conflicts,
        "unique_id_path_sha": all(
            len({r[key] for r in v3}) == len(v3)
            for key in ("image_id", "relative_path", "checksum")
        ),
        "test_list_order_labels_sha_unchanged": test2 == test3 and len(test3) == 25250,
        "fingerprint": _fingerprint_v3(
            v3, exclusions, metadata["source_split_fingerprint"], compatible
        )
        == metadata["v3_fingerprint"],
        "split_csv": all(
            load_csv(target / f"{s}.csv") == [r for r in v3 if r["split"] == s]
            for s in ("train", "val", "test")
        ),
        "counts": dict(Counter(r["split"] for r in v3)) == metadata["split_counts"],
        "paths_and_class_ids": row_checks["per_class_counts"] == metadata["per_class_counts"],
    }
    if not all(tests.values()):
        raise ValueError(f"V3 table checks failed: {tests}")
    return (
        {
            "status": "PASS",
            "checks": tests,
            "split_counts": metadata["split_counts"],
            "classes": len(classes),
            "canonical_config_hash": config_fingerprint(config_path, classes_path),
            "published_legacy_config_hash": compatible,
            "manifest_sha256": sha256(target / "dataset_manifest.csv"),
            "exclusions": exclusions,
            "v2_v3_test_identity_sha256": hashlib.sha256(
                json.dumps(test3, separators=(",", ":")).encode()
            ).hexdigest(),
        },
        v3,
        metadata,
        labels,
    )


def bounded_batch(workspace, rows, metadata, labels, raw_root, output):
    """Audit only 202 selected file hashes and decode two train/val items per profile."""
    if not raw_root.is_dir():
        return {"status": "BLOCKED", "reason": "Raw image root unavailable"}
    classes = [x["class_key"] for x in labels["labels"]]
    selected = []
    for split in ("train", "val"):
        by_class = {}
        for row in rows:
            if row["split"] == split:
                by_class.setdefault(row["class_key"], row)
        selected.extend(by_class[key] for key in classes)
    sample = output / "sample_manifest"
    sample.mkdir()
    with (sample / "dataset_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(selected)
    for name, value in {
        "labels.json": labels,
        "dataset_metadata.json": {
            "schema_version": "3.0",
            "dataset_version": "v3",
            "root": str(raw_root),
            "sample_only": True,
            "source_v3_fingerprint": metadata["v3_fingerprint"],
            "split_counts": {"train": 101, "val": 101},
        },
    }.items():
        (sample / name).write_text(json.dumps(value, indent=2), encoding="utf-8")
    result = {
        "status": "PASS",
        "sample_only": True,
        "selected_train": 101,
        "selected_val": 101,
        "selected_test": 0,
        "models": {},
    }
    if (raw_root / "meta/classes.txt").read_text(encoding="utf-8").splitlines() != classes:
        raise ValueError("Raw official classes differ from the 101-label contract")
    official_test = (raw_root / "meta/test.txt").read_text(encoding="utf-8").splitlines()
    if official_test != [r["image_id"] for r in rows if r["split"] == "test"]:
        raise ValueError("V3 test order/IDs differ from official metadata")
    result["official_metadata"] = "PASS; metadata only, no test image opened"
    result["module_source"] = str(Path(__file__).resolve())
    for name in ("resnet18", "efficientnet_b0"):
        config = yaml.safe_load(
            (workspace / f"configs/v3/{name}_rtx3050.yaml").read_text(encoding="utf-8")
        )
        if config["expected_dataset_version"] != "v3" or config["expected_num_classes"] != 101:
            raise ValueError("Model config is not pinned to V3 / 101 classes")
        profile = preprocessing(name)
        model_result = {"config": "PASS", "batches": {}}
        for split in ("train", "val"):
            dataset = ManifestDataset(
                sample,
                split,
                build_transform(profile, train=split == "train"),
                root_override=raw_root,
            )
            images, targets = next(iter(DataLoader(dataset, batch_size=2, num_workers=0)))
            if tuple(images.shape) != (2, 3, 224, 224) or not torch.isfinite(images).all():
                raise ValueError("Real batch shape or finite-value check failed")
            if targets.tolist() != [0, 1] or targets.dtype != torch.int64:
                raise ValueError("Batch target IDs differ from fixed mapping")
            if split == "val" and not torch.equal(dataset[0][0], dataset[0][0]):
                raise ValueError("Validation transform is not deterministic")
            model_result["batches"][split] = {
                "shape": list(images.shape),
                "dtype": str(images.dtype),
                "targets": targets.tolist(),
                "finite": True,
            }
        # Disposable random model: shape contract only, no trained-inference claim or download.
        model = create_model(name, 101, pretrained=False).eval()
        with torch.inference_mode():
            logits = model(images)
        if tuple(logits.shape) != (2, 101) or not torch.isfinite(logits).all():
            raise ValueError("Classifier output does not match 101 labels")
        model_result["untrained_architecture_output"] = list(logits.shape)
        result["models"][name] = model_result
        del model
    result["no_training_or_download"] = True
    return result


def checkpoint_smoke(directory, labels, manifest_path, raw_root, rows):
    """Accept only a trained release bound to this exact V3 contract, never relabel V2."""
    if directory is None:
        return {"status": "BLOCKED", "reason": "No compatible V3 checkpoint supplied"}
    config = json.loads((directory / "model_config.json").read_text(encoding="utf-8"))
    checkpoint_labels = json.loads((directory / "labels.json").read_text(encoding="utf-8"))
    if (
        not config.get("trained")
        or config.get("dataset_version") != "v3"
        or config.get("manifest_sha256") != sha256(manifest_path)
        or checkpoint_labels != labels
    ):
        return {
            "status": "BLOCKED",
            "reason": "Checkpoint is not trained on this exact V3 manifest/label contract",
            "checkpoint_dataset_version": config.get("dataset_version"),
            "trained": config.get("trained"),
        }
    from food_assistant.services.model_registry import Release

    release = Release(directory, "cpu")
    row = next(r for r in rows if r["split"] == "val")
    with Image.open(raw_root / row["relative_path"]) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        predictions = release.predict(image, top_k=3)
    return {"status": "PASS", "predictions": [x.model_dump() for x in predictions]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    workspace = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    if not output.is_relative_to(workspace / "evidence/linh_v3"):
        parser.error("Output must be a new folder under evidence/linh_v3")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    report, rows, metadata, labels = table_checks(workspace)
    result = {"tables": report}
    try:
        result["real_batch"] = bounded_batch(
            workspace, rows, metadata, labels, args.raw_root.resolve(), output
        )
        result["inference"] = checkpoint_smoke(
            args.checkpoint,
            labels,
            workspace / "data/splits/v3/dataset_manifest.csv",
            args.raw_root.resolve(),
            rows,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        result["execution_error"] = {"status": "FAIL", "reason": str(exc)}
    baseline = read_evidence_json(
        Path("data/reports/elt/v2/phase_2_5_verification_retry/food101_report.json")
    )
    result["historical_raw"] = {
        "scope": "historical only; no full raw rehash in this run",
        "images": baseline["actual_image_count"],
        "duplicate_groups": baseline["duplicate_content_groups"],
        "official_train_test_duplicate_groups": baseline["train_test_duplicate_hashes"],
    }
    (output / "integration_checks.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value.get("status", "RECORDED") for key, value in result.items()}))
    if "execution_error" in result or result["real_batch"]["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
