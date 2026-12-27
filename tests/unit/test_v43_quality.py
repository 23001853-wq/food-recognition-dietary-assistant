import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.models import efficientnet_b0

from food_assistant.ml.gradcam import grad_cam
from food_assistant.ml.quality import denoise_if_needed, measure_quality


def smooth():
    y, x = np.mgrid[0:256, 0:300]
    return np.stack([x / 2 + 40, y / 2 + 50, (x + y) / 4 + 40], 2).astype(np.uint8)


def test_quality_reacts_to_light_and_detail():
    flat = measure_quality(np.full((64, 64, 3), 100, np.uint8))
    assert flat == pytest.approx(dict(sharpness=0, brightness=100, contrast=0, entropy=0))
    detail = np.random.default_rng(0).integers(0, 256, (64, 64, 3), np.uint8)
    assert measure_quality(detail)["sharpness"] > 1000


def test_only_noisy_images_are_filtered():
    clean = Image.fromarray(smooth())
    assert denoise_if_needed(clean) == (clean, False)
    noisy = smooth()
    draw = np.random.default_rng(1).random(noisy.shape[:2])
    noisy[draw < 0.03], noisy[draw > 0.97] = 0, 255
    result, filtered = denoise_if_needed(Image.fromarray(noisy))
    error = [np.abs(np.asarray(a).astype(int) - smooth()).mean() for a in (noisy, result)]
    assert filtered and error[1] < error[0] / 4


def test_grad_cam_returns_a_normalised_map():
    torch.manual_seed(0)
    model = efficientnet_b0(num_classes=3).eval()
    heat, index, score = grad_cam(model, torch.randn(1, 3, 224, 224), 2)
    assert heat.shape == (224, 224) and heat.min() >= 0 and heat.max() <= 1 and index == 2
    assert 0 < score < 1 and all(p.grad is None for p in model.parameters())
