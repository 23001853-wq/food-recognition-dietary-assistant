"""Kaggle read-only inputs, environment checks and schema-bound transform invocation."""

import importlib.metadata
import json
import shutil
import sys
from pathlib import Path

import torch

from .inventory import digest, official
from .visual import run


def verify(root: Path) -> dict:
    """Check extracted package contents against the accompanying allowlist."""
    manifest = json.loads((root / "package.json").read_text())
    if not manifest["files"] or any(
        not (root / k).resolve().is_relative_to(root.resolve()) or digest(root / k) != v
        for k, v in manifest["files"].items()
    ):
        raise ValueError("Invalid package")
    return manifest


def preflight(root: Path, data: Path, weights: Path, out: Path) -> dict:
    """Fail before inference on missing packages, weights or incompatible input IDs."""
    import faiss

    if not callable(faiss.IndexFlatIP):
        raise RuntimeError("Missing inference dependencies")
    manifest = verify(root)
    cfg = {
        **json.loads((root / "configs/v41/local.json").read_text()),
        **json.loads((root / "configs/v41/visual.json").read_text()),
        "raw": str(data / "raw"),
        "v3": str(data / "v3"),
        "inventory": str(data / "inventory"),
    }
    train, _ = official(cfg)
    if digest(weights / cfg["sscd"]) != cfg["sscd_hash"]:
        raise ValueError("Unexpected weights")
    if not (data / "inventory/state.json").is_file():
        raise ValueError("Missing inventory")
    print(
        dict(
            source=manifest["fingerprint"],
            train=len(train),
            gpu=torch.cuda.is_available(),
            version=torch.__version__,
            python=sys.version,
            free=shutil.disk_usage(out).free,
            faiss=importlib.metadata.version("faiss-cpu"),
        )
    )
    return cfg


def execute(mode: str, root: Path, data: Path, weights: Path, out: Path) -> Path:
    """Run only on explicitly mounted Kaggle inputs and a writable working directory."""
    if not all(p.resolve().is_relative_to("/kaggle/input") for p in (root, data, weights)):
        raise ValueError("Expected Kaggle inputs")
    if not out.resolve().is_relative_to("/kaggle/working"):
        raise ValueError("Expected Kaggle working")
    cfg = preflight(root, data, weights, out)
    if mode == "PREFLIGHT":
        return out
    if mode != "VISUAL":
        raise ValueError(mode)
    return run(cfg, weights, out, full=True)
