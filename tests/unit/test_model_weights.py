"""Pretrained weights need a verified file unless the caller asks for the torch.hub cache."""

import pytest

from food_assistant.ml import model_factory


def test_pretrained_weights_are_never_implicit(monkeypatch):
    """The default refuses missing files; the V3 trainer opts in to hash-checked hub weights."""
    with pytest.raises(ValueError, match="approved local file"):
        model_factory.create_model("efficientnet_b0", 2, pretrained=True)
    with pytest.raises(ValueError, match="torch.hub"):
        model_factory.create_model("resnet50", 2, pretrained=True, hub_weights=True)

    class Weights:
        def get_state_dict(self, progress, check_hash):
            assert check_hash
            return model_factory.resnet18(weights=None).state_dict()

    monkeypatch.setitem(model_factory.HUB_WEIGHTS, "resnet18", Weights())
    model = model_factory.create_model("resnet18", 2, pretrained=True, hub_weights=True)
    assert model.fc.out_features == 2
