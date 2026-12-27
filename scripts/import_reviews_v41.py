"""Validate blind review exports without changing a single split or raw file."""

import json
import sys
from pathlib import Path

from food_assistant.data_pipeline.atomic import atomic_write_json
from food_assistant.v41.inventory import digest, official
from food_assistant.v41.review import copy_groups, reconcile


def collect(cfg, paths):
    """Bind votes to the existing Train-only questionnaire and retain all disagreements."""
    root = Path(cfg["output"])
    html = (root / "pairs_v2.html").read_text(encoding="utf8")
    pairs = json.loads(html.split("const cases=")[1].split(",base=")[0])
    pool = set(official(cfg)[0])
    if any(i not in pool for pair in pairs for i in pair):
        raise ValueError("Unauthorized pair")
    votes = reconcile(pairs, [json.loads(p.read_text(encoding="utf8")) for p in paths])
    evidence = dict(
        questionnaire=digest(root / "pairs_v2.html"),
        sources=[digest(p) for p in paths],
        pending=sum(v == "pending" for v in votes.values()),
        groups=copy_groups(votes),
        decisions=[dict(left=a, right=b, status=v) for (a, b), v in votes.items()],
    )
    if paths:
        target = root / "votes" / ("_".join(h[:12] for h in evidence["sources"]) + ".json")
        atomic_write_json(target, evidence)
    return evidence


if __name__ == "__main__":
    result = collect(
        json.loads(Path("configs/v41/local.json").read_text()), list(map(Path, sys.argv[1:]))
    )
    print("pending", result["pending"], "copy groups", len(result["groups"]))
