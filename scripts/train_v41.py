"""V4.1 classification command line."""

import argparse
import json
from pathlib import Path

from food_assistant.v41.training import export, run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--mode", choices=["TRAIN", "RESUME", "EXPORT"], default="TRAIN")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    print(export(Path(cfg["output"])) if args.mode == "EXPORT" else run(cfg, args.mode == "RESUME"))
