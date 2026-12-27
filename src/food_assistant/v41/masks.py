"""Manual polygon masks, segmentation validation and a shared RGB fallback."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from food_assistant.data_pipeline.atomic import atomic_write_json

from .inventory import digest

BACKGROUND, FOOD, OTHER, PLATE, IGNORE = 0, 1, 2, 3, 255
PALETTE = {BACKGROUND: "black", FOOD: "lime", OTHER: "gold", PLATE: "cyan", IGNORE: "magenta"}


def raster(size, polygons):
    """Rasterize ordered rings. Later polygons correct overlapping regions."""
    mask = Image.new("L", size, BACKGROUND)
    draw = ImageDraw.Draw(mask)
    for label, points in polygons:
        if (
            label not in PALETTE
            or len(set(map(tuple, points))) < 3
            or not all(0 <= x < size[0] and 0 <= y < size[1] for x, y in points)
        ):
            raise ValueError("Invalid polygon")
        draw.polygon(list(map(tuple, points)), fill=label)
    return mask


def save_manual(folder: Path, image_id: str, size, polygons, annotator: str):
    """Store a new manual annotation draft, never promote it into verified ground truth."""
    mask = raster(size, polygons)
    if FOOD not in np.asarray(mask) or not annotator.strip():
        raise ValueError("Target or annotator missing")
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "mask.png"
    mask.save(path)
    atomic_write_json(
        folder / "annotation.json",
        dict(
            image_id=image_id,
            source="manual",
            review="pending",
            annotator=annotator,
            polygons=polygons,
            sha256=digest(path),
        ),
    )


def measures(truth, pred):
    """Compute per-image metrics. Ambiguous pixels are ignored, absent denominators undefined."""
    y = np.asarray(truth)
    p = np.asarray(pred)
    if (
        y.ndim != 2
        or y.shape != p.shape
        or not np.isin(y, list(PALETTE)).all()
        or not np.isin(p, [0, 1]).all()
    ):
        raise ValueError("Label or dimension mismatch")
    # Other food is not part of the target region under this evaluation policy.
    fg = y == FOOD
    valid = y != IGNORE
    plate = y == PLATE
    p = p.astype(bool) & valid
    tp = int((p & fg).sum())
    tn = int((~p & ~fg & valid).sum())
    fp = int((p & ~fg).sum())
    fn = int((~p & fg).sum())

    def ratio(a, b):
        return float(a / b) if b else None

    return dict(
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        iou=ratio(tp, tp + fp + fn),
        background_iou=ratio(tn, tn + fp + fn),
        dice=ratio(2 * tp, 2 * tp + fp + fn),
        retention=ratio(tp, tp + fn),
        precision=ratio(tp, tp + fp),
        removal=ratio(tn, tn + fp),
        plate_leakage=ratio((p & plate).sum(), plate.sum()),
        empty=not bool(p.any()),
    )


def extract(rgb: Image.Image, pred, policy: dict):
    """Apply the same predicted mask policy at training and inference, retaining all components."""
    if policy["mode"] == "rgb":
        return rgb, None, "rgb"
    if policy["mode"] not in {"crop", "mask"}:
        raise ValueError("Unknown preprocessing")
    if pred is None:
        return rgb, None, "missing"
    p = np.asarray(pred)
    if p.shape != rgb.size[::-1] or not np.isin(p, [0, 1]).all():
        return rgb, None, "invalid"
    if not policy["min_area"] < p.mean() < policy["max_area"]:
        return rgb, None, "area"
    mask = Image.fromarray(p.astype("uint8") * 255)
    box = mask.getbbox()
    if policy["mode"] == "mask":
        rgb = Image.composite(rgb, Image.new("RGB", rgb.size, tuple(policy["background"])), mask)
    return rgb.crop(box), box, "ok"
