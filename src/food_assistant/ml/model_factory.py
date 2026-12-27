import hashlib
from pathlib import Path

import torch
import torchvision
from torchvision.models import (
    EfficientNet_B0_Weights,
    MobileNet_V3_Large_Weights,
    ResNet18_Weights,
    ResNet50_Weights,
    efficientnet_b0,
    mobilenet_v3_large,
    resnet18,
    resnet50,
)

RESIDUAL_MODELS = {"resnet18": resnet18, "resnet50": resnet50}
HEAD_MODELS = {"efficientnet_b0": efficientnet_b0, "mobilenet_v3_large": mobilenet_v3_large}
HUB_WEIGHTS = {
    "resnet18": ResNet18_Weights.IMAGENET1K_V1,
    "efficientnet_b0": EfficientNet_B0_Weights.IMAGENET1K_V1,
}
WEIGHT_FILENAMES = {
    "resnet50": Path(ResNet50_Weights.IMAGENET1K_V1.url).name,
    "mobilenet_v3_large": Path(MobileNet_V3_Large_Weights.IMAGENET1K_V1.url).name,
    "resnet18": "resnet18-f37072fd.pth",
    "efficientnet_b0": "efficientnet_b0_rwightman-7f5810bc.pth",
}


def resolve_pretrained_weights(
    name, weights_root, expected_sha256, expected_torchvision_version=None
):
    """Resolve the torchvision-approved checkpoint filename and verify its full digest."""
    if name not in WEIGHT_FILENAMES:
        raise ValueError(f"Unsupported pretrained architecture: {name}")
    if not expected_sha256 or len(expected_sha256) != 64:
        raise ValueError("Pretrained initialization requires an approved full SHA-256")
    if expected_torchvision_version != torchvision.__version__:
        raise ValueError("Pretrained weight approval must match the active torchvision version")
    path = Path(weights_root) / WEIGHT_FILENAMES[name]
    if not path.is_file():
        raise FileNotFoundError(f"Approved pretrained weights are missing: {path.name}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest().lower() != expected_sha256.lower():
        raise ValueError("Pretrained weights SHA-256 does not match the approved digest")
    return path


def create_model(
    name,
    num_classes,
    pretrained=False,
    weights_path=None,
    expected_sha256=None,
    expected_torchvision_version=None,
    hub_weights=False,
):
    """Create a classifier from verified local weights, or the torch.hub cache if requested."""
    state = None
    if pretrained and hub_weights:
        if name not in HUB_WEIGHTS:
            raise ValueError(f"No torch.hub weights configured for {name}")
        state = HUB_WEIGHTS[name].get_state_dict(progress=True, check_hash=True)
    elif pretrained:
        if weights_path is None:
            raise ValueError("Pretrained initialization requires an approved local file")
        checked_path = resolve_pretrained_weights(
            name,
            Path(weights_path).parent,
            expected_sha256,
            expected_torchvision_version,
        )
        state = torch.load(checked_path, map_location="cpu", weights_only=True)
    if name in RESIDUAL_MODELS:
        model = RESIDUAL_MODELS[name](weights=None)
        if state is not None:
            model.load_state_dict(state, strict=True)
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    elif name in HEAD_MODELS:
        model = HEAD_MODELS[name](weights=None)
        if state is not None:
            model.load_state_dict(state, strict=True)
        model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, num_classes)
    else:
        raise ValueError(f"Unsupported CNN: {name}")
    return model
