"""Inspect a mounted official Food-101 source on a private Kaggle GPU run."""

import hashlib
import json
import shutil
import time
from pathlib import Path

import torch

INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working/preflight.json")
EXPECTED_CLASSES = 101
EXPECTED_TRAIN = 75750
EXPECTED_TEST = 25250
REQUIRE_GPU = True


def main():
    """Record GPU availability and dataset membership without opening Test images."""
    started = time.monotonic()
    result = dict(
        status="FAIL",
        gpu=torch.cuda.is_available(),
        torch=str(torch.__version__),
        protected_test_images_opened=0,
    )
    try:
        candidates = [
            p.parent for p in INPUT.rglob("meta/train.txt") if (p.parent / "test.txt").is_file()
        ]
        if len(candidates) != 1:
            raise ValueError(f"Expected one complete metadata source, found {len(candidates)}")
        meta = candidates[0]
        root = meta.parent
        train = (meta / "train.txt").read_text().splitlines()
        test = (meta / "test.txt").read_text().splitlines()
        classes = (meta / "classes.txt").read_text().splitlines()
        if (len(train), len(test), len(classes)) != (
            EXPECTED_TRAIN,
            EXPECTED_TEST,
            EXPECTED_CLASSES,
        ):
            raise ValueError("Incomplete official pool")
        if set(train) & set(test) or len(set(train)) != len(train):
            raise ValueError("Official membership overlap")
        missing = [key for key in train if not (root / "images" / f"{key}.jpg").is_file()]
        if missing:
            raise ValueError(f"Missing Train images: {len(missing)}")
        if not torch.cuda.is_available() and REQUIRE_GPU:
            raise RuntimeError("GPU not assigned")
        if torch.cuda.is_available():
            sample = torch.randn(8, 3, 64, 64, device="cuda")
            layer = torch.nn.Conv2d(3, 8, 3).cuda()
            layer(sample).square().mean().backward()
            torch.cuda.synchronize()
        result.update(
            status="PASS",
            raw=str(root),
            classes=len(classes),
            train=len(train),
            test=len(test),
            gpu_name=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            vram=torch.cuda.get_device_properties(0).total_memory
            if torch.cuda.is_available()
            else None,
            gpu_forward_backward="PASS" if torch.cuda.is_available() else "NOT_RUN",
            free_disk=shutil.disk_usage(OUTPUT.parent).free,
            metadata={
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (meta / "train.txt", meta / "test.txt", meta / "classes.txt")
            },
        )
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        result["seconds"] = time.monotonic() - started
        OUTPUT.write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
