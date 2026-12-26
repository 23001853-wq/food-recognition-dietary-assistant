"""Measure SSCD retrieval for exact pixel controls within the official train pool."""

import hashlib
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import torch
from torchvision import transforms as T

from food_assistant.data_pipeline.atomic import atomic_write_json
from food_assistant.ml.transforms import preprocessing
from food_assistant.v41.inventory import canonical, digest, official
from food_assistant.v41.visual import neighbors, normalize


@torch.inference_mode()
def probe(cfg, weights, groups):
    """Query known pixel pairs plus same-class distractors without assigning negative labels."""
    train, _ = official(cfg)
    known = {i for group in groups for i in group}
    if not known <= set(train) or digest(weights) != cfg["sscd_hash"]:
        raise ValueError("Invalid input")
    ordered = sorted(train, key=lambda i: hashlib.sha256(i.encode()).digest())
    ids = sorted(
        known
        | {
            next(i for i in ordered if i not in known and i.split("/")[0] == key.split("/")[0])
            for key in known
        }
    )
    paths = [Path(cfg["raw"]) / "images" / f"{i}.jpg" for i in ids]
    torch.set_num_threads(cfg["threads"])
    model = torch.jit.load(str(weights), map_location="cpu").eval()
    contract = preprocessing("efficientnet_b0")
    transform = T.Compose(
        [T.Resize([cfg["side"]] * 2), T.ToTensor(), T.Normalize(contract["mean"], contract["std"])]
    )
    started = time.monotonic()
    vectors = normalize(
        torch.cat(
            [
                model(
                    torch.stack(
                        [transform(canonical(p.read_bytes())) for p in paths[o : o + cfg["batch"]]]
                    )
                )
                for o in range(0, len(paths), cfg["batch"])
            ]
        )
    )
    pairs = neighbors(vectors, cfg["k"])
    evidence = [
        dict(
            left=a,
            right=b,
            file_match=digest(paths[ids.index(a)]) == digest(paths[ids.index(b)]),
            cosine=float(vectors[ids.index(a)] @ vectors[ids.index(b)]),
            retrieved=all(ids.index(j) in dict(pairs[ids.index(i)]) for i, j in [(a, b), (b, a)]),
        )
        for group in groups
        for a, b in combinations(group, 2)
    ]
    return dict(seconds=time.monotonic() - started, ids=ids, pairs=evidence)


if __name__ == "__main__":
    cfg = {
        **json.loads(Path("configs/v41/local.json").read_text()),
        **json.loads(Path("configs/v41/visual.json").read_text()),
    }
    groups = json.loads(Path("reports/v4.1/phase_02/metrics.json").read_text())["equal_pixels"]
    result = probe(cfg, Path(sys.argv[1]) / cfg["sscd"], groups)
    atomic_write_json(Path("reports/v4.1/phase_03/pixel_probe.json"), result)
    print(
        len(result["ids"]),
        len(result["pairs"]),
        sum(p["file_match"] for p in result["pairs"]),
        sum(p["retrieved"] for p in result["pairs"]),
    )
