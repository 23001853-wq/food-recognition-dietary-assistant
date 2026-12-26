"""Validate local Kaggle mounts using metadata and no extracted image copies."""

import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from food_assistant.data_pipeline.atomic import atomic_write_json
from food_assistant.v41.inventory import digest


def check(source, train, weights):
    """Check package isolation and execute the bundled preflight in a separate interpreter."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        with zipfile.ZipFile(source) as archive:
            archive.extractall(root / "source")
        with zipfile.ZipFile(train) as archive:
            names = archive.namelist()
            photos = {n for n in names if n.startswith("raw/images/")}
            for name in set(names) - photos:
                archive.extract(name, root / "data")
            ids = (root / "data/raw/meta/train.txt").read_text().splitlines()
            test = set((root / "data/raw/meta/test.txt").read_text().splitlines())
            if set(ids) & test or {f"raw/images/{i}.jpg" for i in ids} != photos:
                raise ValueError("Archive isolation")
            metadata = json.loads(archive.read("package.json"))
            state = json.loads(archive.read("inventory/state.json"))
            for shard, value in state["files"].items():
                data = archive.read("inventory/" + shard)
                if hashlib.sha256(data).hexdigest() != value or any(
                    metadata["files"]["raw/" + r["relative_path"]] != r["file_hash"]
                    for r in json.loads(data)
                ):
                    raise ValueError("Package does not match inventory")
        code = """import sys
from pathlib import Path
sys.path.insert(0,str(Path('source/src').resolve()))
from food_assistant.v41.kaggle import preflight
preflight(Path('source'),Path('data'),Path(sys.argv[1]),Path.cwd())
"""
        subprocess.run([sys.executable, "-c", code, str(weights.resolve())], cwd=root, check=True)
        return dict(
            source=digest(source),
            train=digest(train),
            train_images=len(photos),
            test_images=0,
            test_ids=len(test),
            members=len(names),
            size=train.stat().st_size,
        )


if __name__ == "__main__":
    source, train, weights = map(Path, sys.argv[1:])
    evidence = check(source, train, weights)
    atomic_write_json(Path("reports/v4.1/phase_01/preflight.json"), evidence)
    print(evidence)
