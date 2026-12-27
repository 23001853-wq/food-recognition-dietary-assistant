"""Synthetic geometry and model-state checks for the V4.1 segmentation workflow."""

import json

import numpy as np
import pytest
import torch
from PIL import Image

from food_assistant.v41.masks import FOOD, IGNORE, save_manual
from food_assistant.v41.segmentation import (
    binary_loss,
    checkpoint,
    create_segmenter,
    load_manual,
    predict,
    resume,
    save_evidence,
    train_step,
)


def test_reload_and_overlays(tmp_path):
    """Ensure annotation binding, immutable draft reload and exact binary crop coordinates."""
    image = Image.new("RGB", (6, 4), "yellow")
    rings = [[FOOD, [[1, 1], [3, 1], [3, 2]]]]
    draft = tmp_path / "draft"
    save_manual(draft, "sample", image.size, rings, "synthetic")
    assert load_manual(draft, "sample", image.size) == rings
    with pytest.raises(ValueError, match="binding"):
        load_manual(draft, "different", image.size)
    with pytest.raises(ValueError, match="geometry"):
        load_manual(draft, "sample", (4, 6))
    path = tmp_path / "pseudo"
    mask = np.zeros((4, 6), dtype=np.uint8)
    mask[1:3, 1:4] = 1
    result = save_evidence(image, [[1, 1, 3, 2]], mask, [0.9], path)
    assert result["crop"] == (1, 1, 4, 3)
    assert not json.loads((path / "evidence.json").read_text())["ground_truth"]
    with Image.open(path / "mask.png") as saved:
        assert np.array_equal(mask, np.asarray(saved))
    assert save_evidence(image, [], mask * 0, [], tmp_path / "empty")["status"] == "empty"


def test_ignore():
    """Changing ignored logits does not affect loss or its gradients."""
    logits = torch.zeros(1, 2, 1, 2, requires_grad=True)
    target = torch.tensor([[[1, IGNORE]]])
    loss = binary_loss(logits, target)
    loss.backward()
    assert not logits.grad[..., 1].any()
    with pytest.raises(ValueError):
        binary_loss(logits, torch.full_like(target, IGNORE))


def test_deeplab(tmp_path):
    """Apply one synthetic update, restore exact parameters, verify output geometry."""
    torch.manual_seed(42)
    images = torch.randn(2, 3, 48, 48)
    masks = torch.randint(0, 2, (2, 48, 48))
    masks[:, 0, :] = IGNORE
    model = create_segmenter()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    parameter = model.classifier[-1].weight
    before = parameter.detach().clone()
    loss = train_step(model, optimizer, images, masks)
    assert np.isfinite(loss) and not torch.equal(before, parameter)
    state = tmp_path / "segmentation.pth"
    checkpoint(state, model, optimizer, 1, "fixture")
    trained = parameter.detach().clone()
    parameter.detach().zero_()
    with pytest.raises(ValueError, match="lineage"):
        resume(state, model, optimizer, "other")
    assert resume(state, model, optimizer, "fixture") == 1
    assert torch.equal(trained, parameter)
    prediction = predict(model, images, (20, 32), 0.5)
    assert prediction.shape == (2, 20, 32) and prediction.dtype == torch.uint8
    print("synthetic loss", loss, "checkpoint bytes", state.stat().st_size)
