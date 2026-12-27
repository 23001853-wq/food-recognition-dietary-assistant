"""Clean a predicted food mask and turn it into classifier inputs."""

import numpy as np
from PIL import Image

from food_assistant.ml.image_ops import closing, connected_components, opening


def clean_mask(mask: np.ndarray, cfg: dict) -> np.ndarray:
    """Open, close, then drop components smaller than a share of the image."""
    value = (np.asarray(mask) > 0).astype(np.uint8)
    value = closing(opening(value, cfg["open_kernel"]), cfg["close_kernel"])
    _, labels, stats = connected_components(value)
    kept = [n for n, s in enumerate(stats, 1) if s[4] >= cfg["min_component"] * value.size]
    return np.isin(labels, kept).astype(np.uint8)


def food_box(mask: np.ndarray, margin: float) -> tuple[int, int, int, int]:
    """Return the foreground bounding box widened by a share of its size."""
    height, width = mask.shape
    left, top, right, bottom = Image.fromarray(mask.astype(np.uint8)).getbbox()
    dx, dy = round((right - left) * margin), round((bottom - top) * margin)
    return max(0, left - dx), max(0, top - dy), min(width, right + dx), min(height, bottom + dy)


def region_input(image: Image.Image, mask: np.ndarray, arm: str, cfg: dict):
    """Return the image for one arm; unusable masks fall back to the untouched image."""
    if arm not in {"rgb", "crop", "mask", "background"}:
        raise ValueError("Unknown region arm")
    if mask.shape != image.size[::-1]:
        raise ValueError("Mask and image sizes differ")
    if arm == "rgb":
        return image, "rgb"
    if not cfg["min_area"] <= mask.mean() <= cfg["max_area"]:
        return image, "fallback"
    if arm == "crop":
        return image.crop(food_box(mask, cfg["margin"])), "ok"
    grey = Image.new("RGB", image.size, tuple(cfg["background"]))
    keep = Image.fromarray(((mask > 0) == (arm == "mask")).astype(np.uint8) * 255)
    return Image.composite(image, grey, keep), "ok"
