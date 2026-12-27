"""Grad-CAM for the torchvision classifiers used in this project."""

import numpy as np
import torch


def target_layer(model):
    """Return the last convolutional stage of a supported classifier."""
    return model.features[-1] if hasattr(model, "features") else model.layer4[-1]


def grad_cam(model, batch: torch.Tensor, class_id: int | None = None):
    """Return a 0-1 heatmap at input size, the explained class and its softmax score."""
    if batch.ndim != 4 or len(batch) != 1:
        raise ValueError("Grad-CAM explains one image at a time")
    kept = {}

    def keep(_, __, output):
        kept["activation"] = output

    handle = target_layer(model).register_forward_hook(keep)
    try:
        with torch.enable_grad():
            logits = model(batch.detach().clone().requires_grad_(True))
            class_id = int(logits.argmax(1)) if class_id is None else class_id
            (gradient,) = torch.autograd.grad(logits[0, class_id], kept["activation"])
    finally:
        handle.remove()
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    heat = (weights * kept["activation"]).sum(1, keepdim=True).clamp(min=0)
    heat = torch.nn.functional.interpolate(
        heat, size=batch.shape[-2:], mode="bilinear", align_corners=False
    )[0, 0]
    heat = heat / heat.max().clamp(min=1e-12)
    score = float(logits.softmax(1)[0, class_id].detach())
    return heat.detach().cpu().numpy().astype(np.float32), class_id, score
