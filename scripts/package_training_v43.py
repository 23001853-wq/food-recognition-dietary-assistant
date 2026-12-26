"""Prepare private Kaggle folders for V4.3 training locally, without uploading anything."""

import json
import shutil
from pathlib import Path

from package_v41 import package

from food_assistant.v41.inventory import digest

ASSETS = Path("artifacts/kaggle/v43-training-assets")
KERNELS = Path("artifacts/kaggle")
PACKAGES = Path("artifacts/reports/v43/packages")
RUNNER = Path("scripts/kaggle_train_v43.py")


def members(settings, release_config, local):
    """Map archive names to the source, configuration and split metadata needed to train."""
    files = {
        p.as_posix(): p
        for pattern in ("src/food_assistant/**/*.py", "configs/v41/*.json", "configs/v43/*.json")
        for p in sorted(Path(".").glob(pattern))
    }
    release = Path(settings["release"])
    evidence = json.loads((release / "evidence.json").read_text(encoding="utf-8"))
    if digest(release / "manifest.json") != evidence["manifest_sha256"]:
        raise ValueError("Release manifest changed")
    files.update({f"data/release/{n}": release / n for n in ("manifest.json", "evidence.json")})
    v3 = Path(local["v3"])
    files.update({f"data/v3/{n}": v3 / n for n in ("test.csv", "dataset_manifest.csv")})
    inventory = Path(release_config["inventory"])
    state = json.loads((inventory / "state.json").read_text(encoding="utf-8"))
    files.update({f"data/inventory/{n}": inventory / n for n in ("state.json", *state["files"])})
    return files


def main():
    """Write a checksum-verified payload and matching private Kaggle metadata."""
    settings, release_config, local = (
        json.loads(Path(p).read_text(encoding="utf-8"))
        for p in ("configs/v43/training.json", "configs/v43/release.json", "configs/v41/local.json")
    )
    kaggle = settings["kaggle"]
    archive = package(
        members(settings, release_config, local), PACKAGES, "source", ["torch", "torchvision"]
    )
    kernel_folder = KERNELS / kaggle["kernel_id"].split("/")[1]
    ASSETS.mkdir(parents=True, exist_ok=True)
    kernel_folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(archive, ASSETS / "payload.zip")
    shutil.copyfile(RUNNER, kernel_folder / "train.py")
    metadata = dict(
        title=kaggle["assets_id"].split("/")[1],
        id=kaggle["assets_id"],
        licenses=[dict(name="other")],
    )
    (ASSETS / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    kernel = dict(
        id=kaggle["kernel_id"],
        title=kaggle["kernel_id"].split("/")[1],
        code_file="train.py",
        language="python",
        kernel_type="script",
        is_private=True,
        enable_gpu=True,
        enable_internet=kaggle["enable_internet"],
        machine_shape=kaggle["accelerator"],
        dataset_sources=[kaggle["assets_id"], kaggle["raw_id"], kaggle["weights_id"]],
        kernel_sources=[],
        competition_sources=[],
        model_sources=[],
    )
    (kernel_folder / "kernel-metadata.json").write_text(
        json.dumps(kernel, indent=2), encoding="utf-8"
    )
    print(ASSETS / "payload.zip", (ASSETS / "payload.zip").stat().st_size, digest(archive))


if __name__ == "__main__":
    main()
