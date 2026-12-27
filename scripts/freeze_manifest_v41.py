"""Publish an immutable version of the existing validated Food-101 split."""

import argparse
import json
from pathlib import Path

from food_assistant.v41.freeze import publish

DEFAULT_CONFIG = Path("configs/v41/release.json")
LOCAL_CONFIG = Path("configs/v41/local.json")


def main():
    """Load versioned policy and publish without modifying raw or previous manifests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--local", type=Path, default=LOCAL_CONFIG)
    options = parser.parse_args()
    print(publish(json.loads(options.config.read_text()), json.loads(options.local.read_text())))


if __name__ == "__main__":
    main()
