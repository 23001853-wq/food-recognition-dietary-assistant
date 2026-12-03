"""Export historical ELT evidence to a new indexed bundle; never restore old paths."""

import argparse
import gzip
import hashlib
import json
import subprocess
from pathlib import Path

SOURCE_COMMIT = "79d72e1c5634c7c2f61cc4d31f59100fd56557ca"


def export_bundle(workspace: Path, output: Path) -> dict:
    """Copy selected Git blobs byte-for-byte (large JSON gzip) with provenance."""
    workspace, output = workspace.resolve(), output.resolve()
    if not output.is_relative_to(workspace / "evidence"):
        raise ValueError("Historical exports must stay under this repository's evidence/")
    if output.exists():
        raise FileExistsError("Refusing to overwrite an existing evidence bundle")
    paths = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", SOURCE_COMMIT], cwd=workspace, text=True
    ).splitlines()
    selected = [
        p
        for p in paths
        if p.startswith("artifacts/reports/elt/")
        or p.startswith("data/reports/elt/v2/phase_2_5_verification_retry/")
        or p.startswith("data/reports/elt/v2/phase_2_6")
        or p.startswith("data/reports/elt/v3/phase_2_7/")
        or p
        in {
            "MODEL_EVALUATION_REPORT.md",
            "TEST_REPORT.md",
            "artifacts/reports/experiment_comparison.csv",
            "artifacts/reports/experiment_comparison.md",
            "artifacts/reports/poc10-rtx3050-v1/frozen_protocol.json",
        }
    ]
    output.mkdir(parents=True)
    index = {
        "schema_version": 1,
        "source_commit": SOURCE_COMMIT,
        "scope": "historical evidence, not a new execution or V3 model evaluation",
        "files": [],
    }
    for source in selected:
        content = subprocess.check_output(
            ["git", "show", f"{SOURCE_COMMIT}:{source}"], cwd=workspace
        )
        compressed = source.endswith(".json") and len(content) > 1_000_000
        name = source + (".gz" if compressed else "")
        saved = output / name
        saved.parent.mkdir(parents=True, exist_ok=True)
        packed = gzip.compress(content, mtime=0) if compressed else content
        saved.write_bytes(packed)
        index["files"].append(
            {
                "source_path": source,
                "source_git_blob": subprocess.check_output(
                    ["git", "rev-parse", f"{SOURCE_COMMIT}:{source}"],
                    cwd=workspace,
                    text=True,
                ).strip(),
                "source_sha256": hashlib.sha256(content).hexdigest(),
                "source_bytes": len(content),
                "stored_path": name,
                "stored_sha256": hashlib.sha256(packed).hexdigest(),
                "encoding": "gzip" if compressed else "identity",
            }
        )
    (output / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("evidence/linh_v3/historical_79d72e1"))
    args = parser.parse_args()
    result = export_bundle(Path.cwd(), args.output)
    print(json.dumps({"files": len(result["files"]), "output": str(args.output)}))
