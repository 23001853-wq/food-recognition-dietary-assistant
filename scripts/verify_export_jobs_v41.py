"""Exercise the packaged Kaggle export entry point using a real local checkpoint."""

import json
import tempfile
import zipfile
from pathlib import Path

from food_assistant.data_pipeline.atomic import atomic_write_json
from food_assistant.v41.inventory import digest
from food_assistant.v41.jobs import run_job

LOG = Path("reports/v4.1/fast/source_package.log")
DESTINATION = Path("artifacts/reports/v41/deadline/kaggle_export_recovery")
MODEL = Path("artifacts/reports/v41/deadline/efficientnet_b0")


def main():
    """Verify source members and recover the inference package without further training."""
    source = Path(LOG.read_text().strip())
    if DESTINATION.exists():
        raise ValueError("Recovery evidence already exists")
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        with zipfile.ZipFile(source) as archive:
            archive.extractall(root)
        report = run_job(
            "export", root, {"run": str(MODEL.resolve()), "device": "cpu"}, DESTINATION
        )
        result = json.loads((DESTINATION / "run/export.json").read_text())
        if any(
            digest(DESTINATION / "run" / name) != expected
            for name, expected in result["checksums"].items()
        ):
            raise ValueError("Recovered export checksum mismatch")
        atomic_write_json(
            Path("reports/v4.1/fast/export_recovery.json"),
            dict(
                status=report["status"],
                source=str(source),
                real_checkpoint=True,
                training_run=False,
                production_eligible=result["production_eligible"],
                persistence="local filesystem only",
            ),
        )
        print(report["status"], DESTINATION)


if __name__ == "__main__":
    main()
