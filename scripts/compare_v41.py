"""Run bounded transfer learning comparisons on exactly the development CSV."""

import json
import os
from pathlib import Path

import torch
import torchvision
from torchvision.models import MobileNet_V3_Large_Weights, ResNet50_Weights

from food_assistant.data_pipeline.atomic import atomic_write_json
from food_assistant.v41.inventory import digest
from food_assistant.v41.training import run

SOURCES = {
    "mobilenet_v3_large": MobileNet_V3_Large_Weights.IMAGENET1K_V1,
    "resnet50": ResNet50_Weights.IMAGENET1K_V1,
}


def provision(source, cache):
    """Check torchvision origin and published hash prefix before using local weights."""
    if not source.url.startswith("https://download.pytorch.org/models/"):
        raise ValueError("Unexpected checkpoint source")
    path = cache / Path(source.url).name
    prefix = path.stem.rsplit("-", 1)[1]
    if not path.exists():
        tmp = path.with_suffix(".pending")
        torch.hub.download_url_to_file(source.url, str(tmp), hash_prefix=prefix, progress=False)
        tmp.rename(path)
    checksum = digest(path)
    if not checksum.startswith(prefix):
        raise ValueError("Unexpected checkpoint digest")
    return dict(
        weights_path=str(path),
        expected_sha256=checksum,
        expected_torchvision_version=torchvision.__version__,
    )


def main():
    """Reuse one split and preprocessing, recording smoke-only performance."""
    settings = json.loads(Path("configs/v41/demo.json").read_text())
    torch.set_num_threads(settings["threads"])
    root = Path(json.loads(Path("configs/v41/local.json").read_text())["output"]) / settings["run"]
    cache = Path(os.environ["LOCALAPPDATA"]) / "food-assistant/v41"
    cache.mkdir(exist_ok=True, parents=True)
    baseline = settings["model"]
    original = json.loads((root / baseline / "config.json").read_text())
    if not original["smoke"] or not original["linear_probe"]:
        raise ValueError("Expected local demo")
    for name, source in SOURCES.items():
        target = root / name
        config = dict(
            original, model=name, output=target.as_posix(), weights=provision(source, cache)
        )
        if not (target / "export.json").exists():
            run(config, resume=(target / "last.pth").exists())
    results = {
        name: json.loads((root / name / "metrics.json").read_text())
        for name in [baseline, *SOURCES]
    }
    atomic_write_json(
        root / "comparison.json",
        dict(smoke_only=True, manifest=digest(Path(original["manifest"])), results=results),
    )
    print({k: r["macro_f1"] for k, r in results.items()})


if __name__ == "__main__":
    main()
