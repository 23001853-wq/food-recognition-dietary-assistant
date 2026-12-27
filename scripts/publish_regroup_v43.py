"""Publish the regrouped V4.3 split from the completed human review."""

import json
from pathlib import Path

from food_assistant.v41.regroup import publish

if __name__ == "__main__":
    target = publish(
        json.loads(Path("configs/v43/release.json").read_text(encoding="utf-8")),
        json.loads(Path("configs/v41/local.json").read_text(encoding="utf-8")),
    )
    print(target)
    print((target / "leakage_audit.json").read_text(encoding="utf-8"))
