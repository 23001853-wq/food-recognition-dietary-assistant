"""Verify the official V3 result and stage a release that the original pointer cannot see."""

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SELECTOR = "efficientnet_b0/v3-rtx3050-v1"
PROTOCOL_HASH = "9389c45ed88502ace9bc4224466f48b815e1ed292af76e331a7a0f63881fdf6b"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_files(root, hashes):
    for filename, expected in hashes.items():
        file = root / filename
        if Path(filename).name != filename or not file.resolve().is_relative_to(root.resolve()):
            raise ValueError("Invalid sealed filename")
        if digest(file) != expected:
            raise ValueError(f"Checksum mismatch: {file}")


def prepare():
    reports = ROOT / "artifacts/reports/food101_v3/evaluation"
    protocol_path = reports / "protocol_20261203.json"
    if digest(protocol_path) != PROTOCOL_HASH:
        raise ValueError("Unexpected frozen protocol")
    protocol = read_json(protocol_path)
    if protocol["preferred_model"] != "efficientnet_b0":
        raise ValueError("Unexpected validation winner")
    picked = next(c for c in protocol["candidates"] if c["model"] == "efficientnet_b0")
    source = ROOT / "artifacts/models/food101_v3" / SELECTOR
    if source.relative_to(ROOT).as_posix() != picked["path"]:
        raise ValueError("Unexpected frozen release path")
    seal = source / "checksum.sha256"
    if digest(seal) != picked["seal_sha256"]:
        raise ValueError("Frozen release seal changed")
    hashes = read_json(seal)
    verify_files(source, hashes)
    for candidate in protocol["candidates"]:
        result = reports / "test_20261203" / candidate["model"]
        test_hashes = read_json(result / "complete.json")
        if not {"metrics.json", "predictions.csv"} <= test_hashes.keys():
            raise ValueError("Missing official test result files")
        verify_files(result, test_hashes)
        metrics = read_json(result / "metrics.json")
        if (
            metrics["protocol_sha256"] != PROTOCOL_HASH
            or metrics["run_id"] != candidate["run_id"]
            or metrics["model"] != candidate["model"]
            or metrics["split"] != "test"
            or metrics["sample_count"] != 25250
        ):
            raise ValueError("Incomplete or mismatched official test results")

    labels = read_json(source / "labels.json")["labels"]
    catalog = read_json(ROOT / "staging/label_catalog_v3.json")
    fields = ("class_id", "class_key")
    if len(labels) != 101 or [tuple(row[key] for key in fields) for row in labels] != [
        tuple(row[key] for key in fields) for row in catalog["labels"]
    ]:
        raise ValueError("Web catalog does not match release mapping")

    output = ROOT / "artifacts/v3-deployment"
    pointer = {"artifact": SELECTOR, "reason": "Highest validation Macro-F1 on Food-101 V3"}
    if output.exists():
        installed = output / "models" / SELECTOR
        verify_files(installed, hashes)
        if digest(installed / seal.name) != picked["seal_sha256"]:
            raise ValueError("Existing deployment seal differs")
        if read_json(output / "current.json") != pointer:
            raise ValueError("Existing deployment pointer differs")
        return output

    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".v3-deployment-") as scratch:
        staged = Path(scratch) / "release"
        installed = staged / "models" / SELECTOR
        installed.mkdir(parents=True)
        for filename in (*hashes, seal.name):
            shutil.copyfile(source / filename, installed / filename)
        verify_files(installed, hashes)
        (staged / "current.json").write_text(json.dumps(pointer, indent=2) + "\n", encoding="utf-8")
        staged.rename(output)
    return output


if __name__ == "__main__":
    print(prepare())
