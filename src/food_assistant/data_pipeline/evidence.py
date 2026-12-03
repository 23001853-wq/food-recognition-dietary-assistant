"""Read immutable, checksum-indexed historical evidence without restoring old paths."""

import gzip
import hashlib
import json
from pathlib import Path


def read_evidence_json(path: Path, workspace: Path | None = None):
    """Prefer explicit current evidence; otherwise resolve an indexed historical JSON blob."""
    path = Path(path)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    root = Path(workspace or Path(__file__).resolve().parents[3]).resolve()
    requested = path.resolve() if path.is_absolute() else (root / path).resolve()
    if not requested.is_relative_to(root):
        raise FileNotFoundError(f"Missing evidence outside the workspace: {path}")
    bundle = root / "evidence/linh_v3/historical_79d72e1"
    index = json.loads((bundle / "index.json").read_text(encoding="utf-8"))
    relative = requested.relative_to(root).as_posix()
    entry = next((x for x in index["files"] if x["source_path"] == relative), None)
    if entry is None:
        raise FileNotFoundError(f"Evidence is not in the historical bundle: {relative}")
    saved = (bundle / entry["stored_path"]).resolve()
    if not saved.is_relative_to(bundle.resolve()):
        raise ValueError("Historical evidence path escapes its bundle")
    packed = saved.read_bytes()
    if hashlib.sha256(packed).hexdigest() != entry["stored_sha256"]:
        raise ValueError("Historical evidence storage checksum mismatch")
    content = gzip.decompress(packed) if entry["encoding"] == "gzip" else packed
    if hashlib.sha256(content).hexdigest() != entry["source_sha256"]:
        raise ValueError("Historical evidence source checksum mismatch")
    return json.loads(content)
