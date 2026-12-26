"""Resume official model downloads and publish only SHA-256-verified weights."""

import concurrent.futures
import hashlib
import json
import os
from pathlib import Path

import requests

CACHE = Path(os.environ["LOCALAPPDATA"]) / "food-assistant/v41"
BLOCK = 6 * 1024 * 1024
RETRIES = 3
TIMEOUT = 45
WORKERS = 4


def complete(folder):
    """Reuse cached byte ranges and verify the official LFS checksum before publication."""
    origin = json.loads((folder / "origin.json").read_text())
    record = next(f for f in origin["siblings"] if f["rfilename"] == "model.safetensors")
    size, checksum = record["lfs"]["size"], record["lfs"]["sha256"]
    target = folder / record["rfilename"]
    if target.exists():
        if hashlib.file_digest(target.open("rb"), "sha256").hexdigest() != checksum:
            raise ValueError("Existing weights differ from source")
        return
    chunks = [(0, folder / "model.safetensors.part")]
    chunks += [(int(p.stem), p) for p in folder.glob("*.slice")]
    chunks += [(int(p.stem), p) for p in folder.glob("*.probe")]
    chunks = sorted((start, p) for start, p in chunks if p.exists())
    intervals = [(start, start + p.stat().st_size) for start, p in chunks]
    cursor, gaps = 0, []
    for start, end in intervals + [(size, size)]:
        while cursor < start:
            stop = min(start, cursor + BLOCK)
            gaps.append((cursor, stop))
            cursor = stop
        cursor = max(cursor, end)

    def fetch(pair):
        start, stop = pair
        path = folder / f"{start}.slice"
        url = f"https://huggingface.co/{origin['id']}/resolve/{origin['sha']}/model.safetensors"
        error = None
        for attempt in range(RETRIES):
            try:
                response = requests.get(
                    url,
                    params={"download": "true", "offset": start},
                    headers={"Range": f"bytes={start}-{stop - 1}"},
                    timeout=TIMEOUT,
                )
                response.raise_for_status()
                if response.status_code != 206 or len(response.content) != stop - start:
                    raise ValueError("Invalid partial response")
                if not response.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                    raise ValueError("Range mismatch")
                path.write_bytes(response.content)
                return start, path
            except (requests.RequestException, ValueError) as exc:
                error = exc
        raise RuntimeError(f"Unresolved range {start}") from error

    print(origin["id"], "missing", sum(b - a for a, b in gaps), flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        chunks += list(pool.map(fetch, gaps))
    pending = folder / "model.safetensors.assembled"
    with pending.open("wb") as stream:
        stream.truncate(size)
        for start, path in sorted(chunks):
            stream.seek(start)
            stream.write(path.read_bytes())
    with pending.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != checksum:
        raise ValueError("Assembled weights failed official checksum")
    pending.rename(target)
    print(origin["id"], "VERIFIED", checksum, flush=True)


def main():
    """Complete previously staged official downloads without changing project datasets."""
    for origin in sorted(CACHE.rglob("origin.json")):
        complete(origin.parent)


if __name__ == "__main__":
    main()
