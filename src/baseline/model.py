import torch
from torch import nn
from torchvision import models


def buildResNet18(
    device: torch.device,
    pretrained: bool = True,
    numClasses: int = 2,
    useDataParallel: bool = True,
) -> nn.Module:
    """
    Build a ResNet-18 classifier for real-vs-inpainted classification.

    Class convention:
        0 -> real
        1 -> inpainted
    """

    if pretrained:
        weights = models.ResNet18_Weights.IMAGENET1K_V1
    else:
        weights = None

    model = models.resnet18(weights=weights)

    inputFeatures = model.fc.in_features

    model.fc = nn.Linear(
        inputFeatures,
        numClasses,
    )

    model = model.to(device)

    if (
        useDataParallel
        and device.type == "cuda"
        and torch.cuda.device_count() > 1
    ):
        model = nn.DataParallel(model)

    return model