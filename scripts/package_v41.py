"""Create versioned input archives locally, never upload or overwrite."""

import hashlib
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

from food_assistant.data_pipeline.atomic import resource_lock
from food_assistant.v41.inventory import digest, official
from food_assistant.v41.kaggle import verify


def package(files: dict, root: Path, kind: str, dependencies: list[str]) -> Path:
    """Stream allowlisted members to staging, independently verify digests then publish."""
    hashes = {key: digest(path) for key, path in files.items()}
    info = dict(
        version="4.1",
        files=hashes,
        dependencies=dependencies,
        usage="Extract at input root. See reports/v4.1/kaggle.md before running.",
        bytes=sum(p.stat().st_size for p in files.values()),
        kind=kind,
    )
    key = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    info["fingerprint"] = key
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{kind}-{key}.zip"
    with resource_lock(target), tempfile.TemporaryDirectory(dir=root) as temp:
        pending = Path(temp) / target.name
        if not target.exists():
            if shutil.disk_usage(root).free < info["bytes"] * 1.1:
                raise ValueError("Insufficient space")
            with zipfile.ZipFile(pending, "w") as z:
                for name, path in files.items():
                    z.write(path, name)
                z.writestr("package.json", json.dumps(info))
        with zipfile.ZipFile(target if target.exists() else pending) as z:
            if json.loads(z.read("package.json")) != info or len(z.namelist()) != len(files) + 1:
                raise ValueError("Invalid manifest")
            for name, expected in hashes.items():
                with z.open(name) as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                        raise ValueError(name)
            if kind == "source":
                z.extractall(temp)
                verify(Path(temp))
        if not target.exists():
            pending.rename(target)
    return target


def inputs(cfg: dict, folder: Path) -> dict:
    """Package only train images and metadata needed to enforce test isolation."""
    train, _ = official(cfg)
    state = json.loads((folder / "state.json").read_text())
    if state["sample"] or not state["complete"] or state["count"] != len(train):
        raise ValueError("Invalid inventory")
    raw = Path(cfg["raw"])
    v3 = Path(cfg["v3"])
    return {
        **{f"raw/images/{i}.jpg": raw / "images" / f"{i}.jpg" for i in train},
        **{f"raw/meta/{n}.txt": raw / "meta" / f"{n}.txt" for n in ("classes", "train", "test")},
        "raw/license_agreement.txt": raw / "license_agreement.txt",
        "v3/test.csv": v3 / "test.csv",
        "v3/dataset_manifest.csv": v3 / "dataset_manifest.csv",
        **{f"inventory/{n}": folder / n for n in ["state.json", *state["files"]]},
    }


if __name__ == "__main__":
    cfg = json.loads(Path("configs/v41/local.json").read_text())
    base = Path(cfg["output"]) / "packages"
    if len(sys.argv) > 1:
        print(package(inputs(cfg, Path(sys.argv[1])), base, "train", ["Food-101", "v3"]))
    else:
        names = [
            "__init__",
            "data_pipeline/__init__",
            "data_pipeline/atomic",
            "ml/__init__",
            "ml/transforms",
            "v41/__init__",
            "v41/inventory",
            "v41/visual",
            "v41/kaggle",
        ]
        paths = [Path("src/food_assistant") / f"{n}.py" for n in names] + [
            Path("configs/v41/local.json"),
            Path("configs/v41/visual.json"),
            Path("reports/v4.1/kaggle.md"),
        ]
        print(
            package(
                {p.as_posix(): p for p in paths},
                base,
                "source",
                [
                    "torch",
                    "torchvision",
                    "numpy",
                    "opencv-python-headless",
                    "Pillow",
                    "faiss-cpu==1.13.2",
                    "setuptools==69.5.1",
                ],
            )
        )
