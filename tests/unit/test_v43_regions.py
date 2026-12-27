import importlib.util
import json

import numpy as np
import pytest
from PIL import Image

from food_assistant.config import PROJECT_ROOT
from food_assistant.ml.regions import clean_mask, food_box, region_input

CFG = json.loads((PROJECT_ROOT / "configs/v43/region_experiment.json").read_text(encoding="utf-8"))


def food_mask():
    mask = np.zeros((200, 200), np.uint8)
    mask[50:150, 60:160] = 1
    return mask


def test_cleaning_removes_specks_and_fills_holes():
    noisy = food_mask()
    noisy[10:13, 10:13] = 1
    noisy[100:104, 100:104] = 0
    assert np.array_equal(clean_mask(noisy, CFG), food_mask())
    assert not clean_mask(np.zeros((50, 50), np.uint8), CFG).any()


def test_arms_split_food_and_background():
    image = Image.new("RGB", (200, 200), "red")
    mask = food_mask()
    kept, removed = (
        np.asarray(region_input(image, mask, a, CFG)[0]) for a in ("mask", "background")
    )
    assert (kept[mask == 1] == [255, 0, 0]).all() and (kept[mask == 0] == 128).all()
    assert (removed[mask == 1] == 128).all() and (removed[mask == 0] == [255, 0, 0]).all()
    assert food_box(mask, 0.05) == (55, 45, 165, 155)
    assert region_input(image, mask, "crop", CFG)[0].size == (110, 110)


def test_unusable_masks_fall_back_to_the_image():
    image = Image.new("RGB", (200, 200), "red")
    for mask in (np.zeros((200, 200), np.uint8), np.ones((200, 200), np.uint8)):
        assert region_input(image, mask, "mask", CFG) == (image, "fallback")
    with pytest.raises(ValueError):
        region_input(image, np.ones((10, 10), np.uint8), "mask", CFG)


def test_kernel_runs_end_to_end_without_test_rows(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "package", PROJECT_ROOT / "scripts/package_regions_v43.py"
    )
    package = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(package)
    package.FOLDER = tmp_path
    spec = importlib.util.spec_from_file_location("kernel", package.write())
    kernel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel)
    cfg = {**kernel.CONFIG, "classes": ["a", "b"], "seeds": [1], "epochs": 1, "batch": 2}
    manifest = []
    for number, split in enumerate(["train", "train", "val", "test"] * 2):
        label = "ab"[number // 4]
        path = tmp_path / "raw" / f"{number}.jpg"
        path.parent.mkdir(exist_ok=True)
        Image.new("RGB", (220, 200), (number * 20, 90, 60)).save(path)
        checksum = kernel.sha256(path) if split != "test" else "never opened"
        manifest.append(
            dict(
                image_id=f"{label}/{number}",
                relative_path=path.name,
                class_key=label,
                split=split,
                checksum=checksum,
            )
        )

    def predictor(image):
        mask = np.zeros(image.size[::-1], np.uint8)
        mask[40:160, 40:160] = 1
        return [[40, 40, 160, 160]], mask

    work = tmp_path / "work"
    regions = kernel.load_regions(tmp_path / "module")
    rows = kernel.choose(manifest, cfg)
    kernel.experiment(
        rows, tmp_path / "raw", work, tmp_path / "cache", cfg, predictor, regions, None, "cpu"
    )
    summary = json.loads((work / "summary.json").read_text())
    assert [r["arm"] for r in summary["runs"]] == cfg["arms"]
    assert summary["images"] == 6 and summary["fallback"] == 0
    assert (work / "masks/clean/a/2.png").is_file()

    assert not {r["split"] for r in rows} & {"test"}
