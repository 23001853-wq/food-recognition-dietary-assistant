"""Train and compare classifiers on the regrouped V4.3 split from read-only Kaggle mounts."""

import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
ASSETS = Path("/kaggle/temp/v43-assets")
WEIGHTS = Path("/kaggle/temp/v43-weights")
WEIGHT_HOST = "https://download.pytorch.org/models/"
WEIGHT_FILES = {
    "efficientnet_b0": "efficientnet_b0_rwightman-7f5810bc.pth",
    "mobilenet_v3_large": "mobilenet_v3_large-8738ca79.pth",
    "resnet50": "resnet50-0676ba61.pth",
}


def sha256(path):
    """Hash one file with bounded memory."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unpack(source, target):
    """Materialize the private payload whether or not Kaggle already extracted it."""
    archives = list(source.rglob("payload.zip"))
    if len(archives) == 1:
        target.mkdir(parents=True, exist_ok=False)
        with zipfile.ZipFile(archives[0]) as archive:
            if any(
                not (target / name).resolve().is_relative_to(target.resolve())
                for name in archive.namelist()
            ):
                raise ValueError("Unsafe archive path")
            archive.extractall(target)
        return target
    packages = [
        p.parent
        for p in source.rglob("package.json")
        if (p.parent / "configs/v43/training.json").is_file()
    ]
    if len(packages) != 1:
        raise ValueError("Mount exactly one V4.3 training payload")
    shutil.copytree(packages[0], target)
    return target


def find_weights(source, name, expected, cache=WEIGHTS):
    """Return an approved ImageNet checkpoint, downloading the official file if not mounted."""
    for path in sorted(source.rglob(WEIGHT_FILES[name])):
        if sha256(path) == expected:
            return path
    import torch

    cache.mkdir(parents=True, exist_ok=True)
    path = cache / WEIGHT_FILES[name]
    torch.hub.download_url_to_file(WEIGHT_HOST + path.name, str(path), progress=False)
    if sha256(path) != expected:
        raise ValueError(f"Unexpected {name} checkpoint")
    return path


def main(source=INPUT, work=WORK, assets=ASSETS, overrides=None):
    """Train every configured model under one protocol, then rank them on validation."""
    root = unpack(source, assets)
    settings = json.loads((root / "configs/v43/training.json").read_text(encoding="utf-8"))
    job = {**settings["job"], **(overrides or {})}
    raw = root / "data/raw"
    if not raw.exists():
        pools = [p.parent.parent for p in source.rglob("meta/classes.txt")]
        if len(pools) != 1:
            raise ValueError(f"Expected one Food-101 source, found {len(pools)}")
        raw.symlink_to(pools[0], target_is_directory=True)
    if job["pretrained"]:
        import torchvision

        job["cnn_weights"] = {
            name: dict(
                weights_path=str(find_weights(source, name, settings["weights_sha256"][name])),
                expected_sha256=settings["weights_sha256"][name],
                expected_torchvision_version=torchvision.__version__,
            )
            for name in settings["models"]
        }
    sys.path.insert(0, str(root / "src"))
    from food_assistant.v41.jobs import run_job

    job.update(data=str(root / "data"), manifest=str(root / "data/release"))
    runs, failures = [], {}
    for name in settings["models"]:
        try:
            report = run_job(
                "classification_training", root, dict(job, model=name), work / f"v43_{name}"
            )
            runs.append(report["result"])
            print(json.dumps(report), flush=True)
        except Exception as error:
            # Keep finished models usable; the kernel still fails after the loop.
            failures[name] = f"{type(error).__name__}: {error}"
            print(json.dumps(dict(model=name, error=failures[name])), flush=True)
    if runs:
        run_job("evaluation", root, dict(runs=runs), work / "v43_comparison")
        print((work / "v43_comparison/validation.json").read_text(), flush=True)
    if failures:
        raise RuntimeError(f"Incomplete comparison: {failures}")
    return runs


if __name__ == "__main__":
    main()
