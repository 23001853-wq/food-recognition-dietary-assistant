"""Run one real development-image inference using local model snapshots."""

import argparse
import json
import os
from pathlib import Path

import torch

from food_assistant.v41.segmentation import grounded_smoke


def main():
    """Select one frozen development ID and emit local, unverified mask evidence."""
    parser = argparse.ArgumentParser()
    default_cache = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "food-assistant/v41"
    parser.add_argument("--weights", type=Path, default=default_cache)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/food-101"))
    parser.add_argument(
        "--controls", type=Path, default=Path("reports/v4.1/phase_03/controls.json")
    )
    parser.add_argument("--output", type=Path, default=Path("artifacts/reports/v41/grounded"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--sample", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    key = json.loads(args.controls.read_text())["ids"][args.sample]
    record = grounded_smoke(
        args.raw / "images" / f"{key}.jpg",
        args.output / key,
        args.weights / "IDEA-Research/grounding-dino-tiny",
        args.weights / "facebook/sam-vit-base",
        args.device,
    )
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
