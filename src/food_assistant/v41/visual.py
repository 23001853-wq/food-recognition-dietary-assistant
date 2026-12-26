"""Produce review candidates from the official train pool only."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms as T

from food_assistant.data_pipeline.atomic import atomic_write_json, resource_lock

from .inventory import canonical, digest, official


def normalize(x):
    """Return contiguous unit vectors and reject invalid model outputs."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Invalid embedding")
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if not (norm > 0).all():
        raise ValueError("Empty embedding")
    return np.ascontiguousarray(x / norm)


def neighbors(x, k):
    """Search exact FAISS inner products excluding self even when vectors tie."""
    import faiss

    x = normalize(x)
    if not 0 < k < len(x):
        raise ValueError("Invalid k")
    index = faiss.IndexFlatIP(x.shape[1])
    index.add(x)
    scores, ids = index.search(x, k + 1)
    return [
        [(int(j), float(s)) for j, s in zip(indices, values, strict=True) if j != i][:k]
        for i, (indices, values) in enumerate(zip(ids, scores, strict=True))
    ]


@torch.inference_mode()
def run(cfg, weights, out, full=False, development=None, allow_cpu_full=False):
    """Find SSCD-neighbor images and report whether each pair has matching class labels."""
    train, refs = official(cfg)
    ids = (
        train
        if full
        else sorted(train, key=lambda i: hashlib.sha256(f"{cfg['seed']}:{i}".encode()).digest())[
            : cfg["sample"]
        ]
    )
    if development is not None:
        if full or len(set(development)) != len(development) or not set(development) <= refs.keys():
            raise ValueError("Development selection must be unique and Train-only")
        ids = list(development)
    elif not full:
        ids = [i for i in ids if i in refs]
    if (
        full
        and not allow_cpu_full
        and (not torch.cuda.is_available() or not Path("/kaggle/working").is_dir())
    ):
        raise RuntimeError("Full extraction requires Kaggle GPU")
    paths = [Path(cfg["raw"]) / "images" / f"{i}.jpg" for i in ids]
    if full:
        inventory = Path(cfg["inventory"])
        state = json.loads((inventory / "state.json").read_text())
        if state["sample"] or not state["complete"] or state["scope"] != "train":
            raise ValueError("Incomplete inventory")
        verified = {}
        for name, expected in state["files"].items():
            if digest(inventory / name) != expected:
                raise ValueError("Invalid inventory")
            verified.update(
                {r["image_id"]: r["file_hash"] for r in json.loads((inventory / name).read_text())}
            )
        if set(verified) != set(train) or any(verified[i] != h for i, h in refs.items()):
            raise ValueError("Inventory mismatch")
        refs = verified
    if digest(weights / cfg["sscd"]) != cfg["sscd_hash"]:
        raise ValueError("sscd digest mismatch")
    key = hashlib.sha256(
        json.dumps(
            [cfg, digest(Path(__file__)), ids, [refs[i] for i in ids]], sort_keys=True
        ).encode()
    ).hexdigest()
    root = out / key
    root.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    torch.set_num_threads(cfg["threads"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with resource_lock(root):
        encoder = torch.jit.load(str(weights / cfg["sscd"]), map_location=device).eval()
        transform = T.Compose(
            [
                T.Resize((cfg["side"], cfg["side"])),
                T.ToTensor(),
            ]
        )
        batches = []
        atomic_write_json(
            root / "progress.json",
            dict(
                stage="embedding",
                processed=0,
                total=len(ids),
                device=device,
                complete=False,
            ),
        )
        for offset in range(0, len(ids), cfg["batch"]):
            shard = root / f"{offset:06}.npz"
            proof = shard.with_suffix(".json")
            selected = paths[offset : offset + cfg["batch"]]
            if proof.exists():
                if digest(shard) != json.loads(proof.read_text())["sha256"]:
                    raise ValueError("Cache corruption")
            else:
                if any(digest(p) != refs[i] for p, i in zip(selected, ids[offset:])):
                    raise ValueError("Image digest mismatch")
                images = [canonical(p.read_bytes()) for p in selected]
                copy = normalize(
                    encoder(torch.stack(list(map(transform, images))).to(device)).cpu()
                )
                if copy.shape != (len(images), cfg["dim"]):
                    raise ValueError("SSCD dimension mismatch")
                np.savez(shard, copy=copy)
                atomic_write_json(proof, dict(sha256=digest(shard)))
            with np.load(shard) as saved:
                batches.append(saved["copy"])
            processed = min(offset + len(selected), len(ids))
            atomic_write_json(
                root / "progress.json",
                dict(
                    stage="embedding",
                    processed=processed,
                    total=len(ids),
                    device=device,
                    seconds=time.monotonic() - start,
                    complete=False,
                ),
            )
        copy = np.vstack(batches)
        atomic_write_json(
            root / "progress.json",
            dict(
                stage="retrieval",
                processed=len(ids),
                total=len(ids),
                device=device,
                complete=False,
            ),
        )
        pairs = neighbors(copy, cfg["k"])
        rows = [
            dict(
                image_id=i,
                class_key=i.split("/")[0],
                candidates=[
                    dict(
                        image_id=ids[j],
                        class_key=ids[j].split("/")[0],
                        similarity=s,
                        label_relation=(
                            "same_label"
                            if ids[j].split("/")[0] == i.split("/")[0]
                            else "different_label"
                        ),
                    )
                    for j, s in pairs[n]
                ],
            )
            for n, i in enumerate(ids)
        ]
        atomic_write_json(
            root / "review.json",
            dict(
                rows=rows,
                seconds=time.monotonic() - start,
                device=device,
                dimensions=copy.shape[1],
                full=full,
            ),
        )
        atomic_write_json(
            root / "progress.json",
            dict(
                stage="completed",
                processed=len(ids),
                total=len(ids),
                device=device,
                seconds=time.monotonic() - start,
                complete=True,
            ),
        )
        return root


if __name__ == "__main__":
    cfg = {
        **json.loads(Path("configs/v41/local.json").read_text()),
        **json.loads(Path("configs/v41/visual.json").read_text()),
    }
    print(run(cfg, Path(sys.argv[1]), Path(cfg["output"]) / "visual"))
