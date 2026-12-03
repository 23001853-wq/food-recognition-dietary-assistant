import csv
import json
from collections import Counter

import pytest
import torch

from food_assistant.ml.datasets import FIELDS, ManifestDataset, load_manifest_contract
from food_assistant.ml.train_utils import cnn_resume_payload, save_checkpoint


def test_hog_memory_guard_stops_before_allocation(monkeypatch):
    from types import SimpleNamespace

    import psutil

    from food_assistant.ml.train_utils import check_hog_memory

    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=2**30))
    with pytest.raises(RuntimeError, match="No fit started"):
        check_hog_memory({"min_available_ram_gib": 5})
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=6 * 2**30))
    check_hog_memory({"min_available_ram_gib": 5})


def test_all_three_101_configs_share_frozen_data_contract():
    import yaml

    from food_assistant.config import PROJECT_ROOT

    directory = PROJECT_ROOT / "configs/food101_101"
    configs = [
        yaml.safe_load((directory / name).read_text())
        for name in ("efficientnet_b0_rtx3050.yaml", "resnet18_rtx3050.yaml", "hog_svm.yaml")
    ]
    for key in (
        "expected_num_classes",
        "expected_dataset_version",
        "expected_manifest_sha256",
        "expected_labels_sha256",
    ):
        assert len({config[key] for config in configs}) == 1
    assert configs[1]["head_epochs"] + configs[1]["fine_tune_epochs"] == 15
    assert configs[1]["batch_size"] * configs[1]["gradient_accumulation_steps"] == 16
    assert all(config["expected_num_classes"] == 101 for config in configs)


def test_hog_101_resource_profile_has_1764_features():
    import numpy as np
    import yaml
    from PIL import Image

    from food_assistant.config import PROJECT_ROOT
    from food_assistant.ml.hog_features import extract_hog

    config = yaml.safe_load((PROJECT_ROOT / "configs/food101_101/hog_svm.yaml").read_text())
    image = Image.fromarray(
        np.random.default_rng(42).integers(0, 256, (100, 150, 3), dtype=np.uint8)
    )
    features = extract_hog(image, config)
    assert config["image_size"] == [64, 64]
    assert features.shape == (1764,) and np.isfinite(features).all()


@pytest.fixture
def cached_manifest(tmp_path):
    labels = [{"class_id": i, "class_key": f"class_{i}"} for i in range(2)]
    rows = [
        {
            "image_id": f"{i}_{split}",
            "relative_path": f"images/{i}_{split}.jpg",
            "class_id": i,
            "class_key": f"class_{i}",
            "split": split,
            "checksum": f"{i * 3 + j:064x}",
            "validation_status": "valid",
        }
        for i in range(2)
        for j, split in enumerate(("train", "val", "test"))
    ]
    (tmp_path / "labels.json").write_text(
        json.dumps({"dataset_version": "fixture", "labels": labels})
    )
    (tmp_path / "dataset_metadata.json").write_text(
        json.dumps(
            {
                "root": str(tmp_path),
                "dataset_version": "fixture",
                "ready_for_training_101": True,
                "official_test_preserved": True,
                "split_counts": dict(Counter(row["split"] for row in rows)),
            }
        )
    )
    with (tmp_path / "dataset_manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return tmp_path, rows


def test_cached_contract_shared_without_reading_raw_images(cached_manifest):
    directory, _ = cached_manifest
    contract = load_manifest_contract(directory, verify_images=False)
    train = ManifestDataset(directory, "train", contract=contract)
    val = ManifestDataset(directory, "val", contract=contract)
    assert train.labels is val.labels
    assert [int(r["class_id"]) for r in train.rows] == [0, 1]
    assert all(r["split"] == "val" for r in val.rows)
    assert len(train) == len(val) == 2


@pytest.mark.parametrize("tamper", ["duplicate_sha", "label_order", "duplicate_path"])
def test_cached_contract_rejects_leakage_and_label_changes(cached_manifest, tamper):
    directory, rows = cached_manifest
    if tamper == "label_order":
        path = directory / "labels.json"
        labels = json.loads(path.read_text())
        labels["labels"].reverse()
        path.write_text(json.dumps(labels))
    else:
        field = "checksum" if tamper == "duplicate_sha" else "relative_path"
        rows[1][field] = rows[0][field]
        with (directory / "dataset_manifest.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    with pytest.raises(ValueError):
        load_manifest_contract(directory, verify_images=False)


def test_initial_and_epoch_resume_payload_are_loadable_without_training(tmp_path):
    model = torch.nn.Linear(2, 3)
    optimizer = torch.optim.AdamW(model.parameters())
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    path = tmp_path / "resume.pth"
    for epoch, best in [(-1, None), (0, model.state_dict())]:
        payload = cnn_resume_payload(
            model,
            optimizer,
            epoch,
            -1,
            None,
            best,
            scaler,
            [],
            0,
            "fixture-sha",
            torch.device("cpu"),
        )
        save_checkpoint(payload, path)
        restored = torch.load(path, map_location="cpu", weights_only=True)
        clone = torch.nn.Linear(2, 3)
        clone.load_state_dict(restored["model"])
        clone_optimizer = torch.optim.AdamW(clone.parameters())
        clone_optimizer.load_state_dict(restored["optimizer"])
        assert restored["epoch"] + 1 == epoch + 1
        torch.testing.assert_close(clone.weight, model.weight)
        assert restored["best_model"] is None if epoch == -1 else restored["best_model"] is not None
