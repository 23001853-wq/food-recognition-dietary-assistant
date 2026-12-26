"""Measure mounted-file I/O and synthetic FAISS timings without altering the active run."""

import hashlib
import json
import subprocess
import sys
import time
from io import BytesIO
from pathlib import Path

INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working/diagnostic.json")
SAMPLE_COUNT = 16
DIMENSION = 512
QUERY_COUNT = 32
THREAD_COUNTS = (4, 1)
SEED = 42


def main():
    """Record real Train read latency separately from random-vector index performance."""
    from PIL import Image

    roots = [path.parent.parent for path in INPUT.rglob("meta/train.txt")]
    if len(roots) != 1:
        raise ValueError("Expected one original Food-101 source")
    raw = roots[0]
    ids = (raw / "meta/train.txt").read_text().splitlines()
    started = time.perf_counter()
    count_bytes = 0
    for key in ids[:SAMPLE_COUNT]:
        path = raw / "images" / f"{key}.jpg"
        first = path.read_bytes()
        hashlib.sha256(first).hexdigest()
        second = path.read_bytes()
        with Image.open(BytesIO(second)) as image:
            image.convert("RGB").load()
        count_bytes += len(first) + len(second)
    result = dict(
        io_seconds=time.perf_counter() - started,
        read_images=SAMPLE_COUNT,
        io_bytes=count_bytes,
        scope="small CPU runtime diagnostic",
        test_images_opened=0,
        model_inference=False,
    )
    atomic = OUTPUT.with_suffix(".pending")
    atomic.write_text(json.dumps(result, indent=2))
    atomic.replace(OUTPUT)
    print(json.dumps(result), flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faiss-cpu==1.13.2"], check=True)
    import numpy as np
    import torch

    torch.set_num_threads(4)
    import faiss
    from threadpoolctl import threadpool_info, threadpool_limits

    result["threadpools_before"] = threadpool_info()
    result["faiss_default_threads"] = faiss.omp_get_max_threads()
    rng = np.random.default_rng(SEED)
    vectors = rng.standard_normal((len(ids), DIMENSION), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    index = faiss.IndexFlatIP(DIMENSION)
    index.add(vectors)
    query = vectors[:QUERY_COUNT]
    result["synthetic_vectors"] = len(vectors)
    result["synthetic_queries"] = QUERY_COUNT
    result["synthetic_dimension"] = DIMENSION
    result["faiss_timings"] = []
    index.search(query[:1], 5)
    started = time.perf_counter()
    index.search(query, 5)
    result["faiss_timings"].append(
        dict(mode="runtime_default", seconds=time.perf_counter() - started)
    )
    for threads in THREAD_COUNTS:
        with threadpool_limits(limits=threads):
            faiss.omp_set_num_threads(threads)
            started = time.perf_counter()
            index.search(query, 5)
            result["faiss_timings"].append(
                dict(mode=f"bounded_{threads}", seconds=time.perf_counter() - started)
            )
    result["status"] = "PASS"
    OUTPUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
