"""Image quality and noise measurements on one standard size, plus conditional denoising."""

import cv2
import numpy as np
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

from food_assistant.ml.image_ops import gaussian_blur, median_filter

SIDE = 256
_RESIZE = T.Resize(SIDE, interpolation=InterpolationMode.BICUBIC)


def standardize(image: Image.Image) -> np.ndarray:
    """Resize the short side to 256 like the classifier, so measurements are comparable."""
    return np.asarray(_RESIZE(image.convert("RGB")))


def measure_quality(rgb: np.ndarray) -> dict:
    """Return sharpness (Laplacian variance), brightness, contrast and histogram entropy."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    histogram = np.bincount(gray.ravel(), minlength=256) / gray.size
    filled = histogram[histogram > 0]
    return dict(
        sharpness=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        brightness=float(gray.mean()),
        contrast=float(gray.std()),
        entropy=float(-(filled * np.log2(filled)).sum()),
    )


def measure_noise(rgb: np.ndarray) -> dict:
    """Estimate impulse noise from isolated extremes and Gaussian noise by Immerkaer's method."""
    extreme = ((rgb <= 2) | (rgb >= 253)).any(axis=2)
    distance = np.abs(rgb.astype(np.int16) - median_filter(rgb, 3)).max(axis=2)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    response = np.abs(cv2.filter2D(gray, -1, kernel))[1:-1, 1:-1]
    return dict(
        impulse=float((extreme & (distance > 60)).mean()),
        sigma=float(np.sqrt(np.pi / 2) * response.mean() / 6),
    )


FILTERS = {
    "none": lambda rgb: rgb,
    "gaussian3": lambda rgb: gaussian_blur(rgb, 3, 0.8),
    "gaussian5": lambda rgb: gaussian_blur(rgb, 5, 1.0),
    "median3": lambda rgb: median_filter(rgb, 3),
    "median5": lambda rgb: median_filter(rgb, 5),
}

# Chosen on half of the val sample and confirmed on the other half (experiment_quality_v43.py).
IMPULSE_LIMIT = 0.01
SIGMA_LIMIT = 8.0


# Val images darker than this lost about five accuracy points.
DARK_LIMIT = 70.0


def is_noisy(noise: dict) -> bool:
    """Decide from measure_noise whether filtering is likely to help."""
    return noise["impulse"] > IMPULSE_LIMIT or noise["sigma"] > SIGMA_LIMIT


def denoise_if_needed(image: Image.Image) -> tuple[Image.Image, bool]:
    """Median-filter noisy images only; clean images are returned untouched."""
    rgb = standardize(image)
    if not is_noisy(measure_noise(rgb)):
        return image, False
    return Image.fromarray(median_filter(rgb, 3)), True
