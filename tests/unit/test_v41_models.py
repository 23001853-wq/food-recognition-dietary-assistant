"""Synthetic CPU checks for shared model and checkpoint support."""

import pytest
import torch

from food_assistant.ml.model_factory import create_model
from food_assistant.ml.train_utils import load_verified_torch_checkpoint, save_checkpoint


@pytest.mark.parametrize("name", ["resnet50", "mobilenet_v3_large", "efficientnet_b0", "resnet18"])
def test_heads(name):
    """All heads must support the same label count and gradient flow."""
    model = create_model(name, 101).eval()
    logits = model(torch.zeros(1, 3, 64, 64))
    assert logits.shape == (1, 101)
    logits.sum().backward()
    assert next(model.parameters()).grad is not None


def test_integrity(tmp_path):
    """Verify byte corruption blocks resume before loading tensor state."""
    target = tmp_path / "mock.pt"
    save_checkpoint({"epoch": 1, "tensor": torch.ones(1)}, target)
    assert load_verified_torch_checkpoint(target)["epoch"] == 1
    target.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        load_verified_torch_checkpoint(target)
