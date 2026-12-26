"""Controlled retrieval stress test on in-memory transformations of real Train images."""

import json
import sys
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import ImageEnhance, ImageOps
from torchvision import transforms as T

from food_assistant.data_pipeline.atomic import atomic_write_json
from food_assistant.ml.near_duplicate import SimilarityPolicy, hamming_distance, perceptual_hash
from food_assistant.ml.transforms import preprocessing
from food_assistant.v41.inventory import canonical, digest, official, pixel_hash
from food_assistant.v41.visual import normalize


def _jpeg(im):
    buffer = BytesIO()
    im.save(buffer, "JPEG", quality=60)
    return canonical(buffer.getvalue())


@torch.inference_mode()
def benchmark(cfg, weights, rows):
    """Compare known-source ranks against a fixed gallery, without tuning or deleting images."""
    import faiss

    train, refs = official(cfg)
    ids = [r["image_id"] for r in rows]
    if (
        len(ids) != cfg["sample"]
        or not set(ids) <= set(train)
        or digest(weights) != cfg["sscd_hash"]
    ):
        raise ValueError("Invalid controls")
    torch.set_num_threads(cfg["threads"])
    model = torch.jit.load(str(weights), map_location="cpu").eval()
    stats = preprocessing("efficientnet_b0")
    transform = T.Compose(
        [T.Resize([cfg["side"]] * 2), T.ToTensor(), T.Normalize(stats["mean"], stats["std"])]
    )

    def encode(images):
        return normalize(
            torch.cat(
                [
                    model(torch.stack([transform(im) for im in images[o : o + cfg["batch"]]]))
                    for o in range(0, len(images), cfg["batch"])
                ]
            )
        )

    paths = [Path(cfg["raw"]) / "images" / f"{i}.jpg" for i in ids]
    if any(digest(p) != refs[i] for p, i in zip(paths, ids, strict=True)):
        raise ValueError("Image drift")
    images = [canonical(p.read_bytes()) for p in paths]
    gallery = encode(images)
    index = faiss.IndexFlatIP(cfg["dim"])
    index.add(gallery)
    policy = SimilarityPolicy()
    hashes = [perceptual_hash(im, policy) for im in images]
    ops = {
        "recompress60": _jpeg,
        "flip": ImageOps.mirror,
        "crop_center_70": lambda im: im.crop(
            (
                int(im.width * 0.15),
                int(im.height * 0.15),
                int(im.width * 0.85),
                int(im.height * 0.85),
            )
        ),
        "brightness_80": lambda im: ImageEnhance.Brightness(im).enhance(0.8),
    }
    result = {}
    for name, operation in ops.items():
        start = time.monotonic()
        queries = list(map(operation, images))
        scores, ranks = index.search(encode(queries), cfg["k"])
        distances = np.array(
            [
                [hamming_distance(q, h) for h in hashes]
                for q in [perceptual_hash(im, policy) for im in queries]
            ]
        )
        result[name] = dict(
            seconds=time.monotonic() - start,
            top1=int((ranks[:, 0] == np.arange(len(ids))).sum()),
            top5=sum(i in r for i, r in enumerate(ranks)),
            phash_top1=int((distances.argmin(1) == np.arange(len(ids))).sum()),
            same_pixels=sum(
                pixel_hash(a) == pixel_hash(b) for a, b in zip(images, queries, strict=True)
            ),
            misses=[
                dict(query=ids[i], best=ids[r[0]], score=float(scores[i, 0]))
                for i, r in enumerate(ranks)
                if r[0] != i
            ],
        )
    return dict(ids=ids, controls=result)


if __name__ == "__main__":
    cfg = {
        **json.loads(Path("configs/v41/local.json").read_text()),
        **json.loads(Path("configs/v41/visual.json").read_text()),
    }
    rows = json.loads(Path(sys.argv[2]).read_text())["rows"]
    result = benchmark(cfg, Path(sys.argv[1]) / cfg["sscd"], rows)
    atomic_write_json(Path("reports/v4.1/phase_03/controls.json"), result)
    print([(k, v["top1"], v["top5"], v["phash_top1"]) for k, v in result["controls"].items()])
