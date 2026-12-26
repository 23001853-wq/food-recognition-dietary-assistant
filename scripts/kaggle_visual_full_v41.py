"""Run full Official Train visual extraction using mounted metadata and original images."""

import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
ASSETS = Path("/kaggle/temp/v41-assets")
WEIGHTS = Path("/kaggle/temp/visual-weights")
DEPENDENCIES = ("faiss-cpu==1.13.2", "setuptools==69.5.1")
SSCD_URL = "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt"


def provision_weights(cfg, weights, torch_module, digest_function):
    """Provision and verify the SSCD checkpoint used for duplicate search."""
    weights.mkdir(parents=True, exist_ok=True)
    source = weights / cfg["sscd"]
    if not source.exists():
        torch_module.hub.download_url_to_file(SSCD_URL, str(source), progress=False)
    if digest_function(source) != cfg["sscd_hash"]:
        raise ValueError("Unexpected SSCD checkpoint")


def main():
    """Verify mounts and checkpoint hashes, then save restartable full-data embeddings."""
    started = time.monotonic()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *DEPENDENCIES], check=True)
    import torch

    archives = list(INPUT.rglob("payload.zip"))
    if len(archives) == 1:
        ASSETS.mkdir(parents=True, exist_ok=False)
        with zipfile.ZipFile(archives[0]) as archive:
            if any(
                not (ASSETS / name).resolve().is_relative_to(ASSETS.resolve())
                for name in archive.namelist()
            ):
                raise ValueError("Unsafe archive path")
            archive.extractall(ASSETS)
    else:
        import shutil

        packages = [
            p.parent
            for p in INPUT.rglob("package.json")
            if (p.parent / "src/food_assistant/v41/visual.py").is_file()
        ]
        if len(packages) != 1:
            raise ValueError("Mount exactly one private metadata/source payload")
        shutil.copytree(packages[0], ASSETS)
    sys.path.insert(0, str(ASSETS / "src"))
    from food_assistant.v41.index import load_index, save_index
    from food_assistant.v41.inventory import digest
    from food_assistant.v41.kaggle import verify
    from food_assistant.v41.visual import run

    verify(ASSETS)
    sources = [
        p.parent.parent for p in INPUT.rglob("meta/train.txt") if (p.parent / "test.txt").is_file()
    ]
    if len(sources) != 1:
        raise ValueError("Mount exactly one original Food-101 source")
    (ASSETS / "data/raw").symlink_to(sources[0], target_is_directory=True)
    cfg = {
        **json.loads((ASSETS / "configs/v41/local.json").read_text()),
        **json.loads((ASSETS / "configs/v41/visual.json").read_text()),
        "raw": str(ASSETS / "data/raw"),
        "v3": str(ASSETS / "data/v3"),
        "inventory": str(ASSETS / "data/inventory"),
    }
    if not torch.cuda.is_available():
        raise RuntimeError("Full extraction requires assigned Kaggle GPU")
    provision_weights(cfg, WEIGHTS, torch, digest)
    print(json.dumps(dict(stage="weights_verified", gpu=torch.cuda.get_device_name())), flush=True)
    output = run(cfg, WEIGHTS, WORK / "visual", full=True)
    import numpy as np

    review = json.loads((output / "review.json").read_text())
    ids = [row["image_id"] for row in review["rows"]]
    arrays = [np.load(path)["copy"] for path in sorted(output.glob("*.npz"))]
    index = save_index(output / "faiss", ids, np.vstack(arrays), cfg["sscd_hash"])
    load_index(index, cfg["sscd_hash"])
    result = dict(
        status="PASS",
        scope="official_train",
        images=len(ids),
        source_sha256=digest(ASSETS / "package.json"),
        gpu=torch.cuda.get_device_name(),
        near_duplicate_pairs=sum(len(row["candidates"]) for row in review["rows"]),
        different_label_pairs=sum(
            candidate["label_relation"] == "different_label"
            for row in review["rows"]
            for candidate in row["candidates"]
        ),
        output=str(output),
        seconds=time.monotonic() - started,
        removed=0,
        relabeled=0,
        threshold_calibrated=False,
        duplicate_quality_independently_validated=False,
        test_images_opened=0,
    )
    (WORK / "full_visual_result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
