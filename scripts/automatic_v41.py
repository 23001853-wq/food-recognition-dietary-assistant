"""Resume local development evidence without running full-data training or uploading."""

import json
import os
import subprocess
import sys
from pathlib import Path

from food_assistant.data_pipeline.atomic import atomic_write_json
from food_assistant.v41.inventory import digest

REPORT = Path("reports/v4.1/fast")
WORK = Path("artifacts/reports/v41/deadline")
STAGES = (
    ("baseline", "scripts/run_demo_v41.py", WORK / "efficientnet_b0/export.json", ()),
    ("comparison", "scripts/compare_v41.py", WORK / "comparison.json", ()),
    ("visual", "scripts/visual_demo_v41.py", WORK / "visual_audit.json", ()),
    (
        "grounded",
        "scripts/grounded_v41.py",
        Path("artifacts/reports/v41/grounded/caesar_salad/3456502/evidence.json"),
        (),
    ),
)


def valid(path):
    """Validate existing export members before reusing an already completed local stage."""
    if not path.is_file():
        return False
    record = json.loads(path.read_text())
    if path.name == "export.json":
        return bool(record["checksums"]) and all(
            digest(path.parent / name) == expected for name, expected in record["checksums"].items()
        )
    return True


def main():
    """Run independent local stages with logs, preserving all successful prior artifacts."""
    REPORT.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment.update(
        PYTHONPATH="src;artifacts/reports/v41_deps;artifacts/reports/grounded_deps",
        PYTHONUTF8="1",
        MPLBACKEND="Agg",
    )
    results = []
    for stage, script, evidence, args in STAGES:
        if valid(evidence):
            results.append(dict(stage=stage, status="PASS", reused=True, evidence=str(evidence)))
            continue
        with (REPORT / f"resume_{stage}.log").open("w", encoding="utf8") as log:
            completed = subprocess.run(
                [sys.executable, "-u", script, *args],
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        success = completed.returncode == 0 and valid(evidence)
        results.append(
            dict(
                stage=stage,
                status="PASS" if success else "BLOCKED",
                code=completed.returncode,
                evidence=str(evidence),
            )
        )
        atomic_write_json(REPORT / "automatic_run.json", results)
    atomic_write_json(REPORT / "automatic_run.json", results)
    print(json.dumps(results, indent=2))
    return int(any(row["status"] == "BLOCKED" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
