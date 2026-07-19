from io import BytesIO

import torch
from PIL import Image, ImageFilter
from torchvision import transforms


IMAGENET_MEAN = [
    0.485,
    0.456,
    0.406,
]

IMAGENET_STD = [
    0.229,
    0.224,
    0.225,
]


CORRUPTION_CONFIGS = {
    "clean": {
        "type": "clean",
        "severity": "none",
    },

    "jpeg90": {
        "type": "jpeg",
        "quality": 90,
        "severity": 90,
    },

    "jpeg70": {
        "type": "jpeg",
        "quality": 70,
        "severity": 70,
    },

    "jpeg50": {
        "type": "jpeg",
        "quality": 50,
        "severity": 50,
    },

    "jpeg30": {
        "type": "jpeg",
        "quality": 30,
        "severity": 30,
    },

    "blur": {
        "type": "blur",
        "radius": 1.5,
        "severity": 1.5,
    },

    "noise": {
        "type": "noise",
        "std": 0.05,
        "severity": 0.05,
    },
}


class JpegCompression:
    """
    Apply JPEG compression by encoding and decoding the PIL image.
    """

    def __init__(self, quality):
        if not 1 <= quality <= 100:
            raise ValueError(
                "JPEG quality must be between 1 and 100."
            )

        self.quality = quality

    def __call__(self, image):
        image = image.convert("RGB")

        buffer = BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=self.quality,
        )

        buffer.seek(0)

        compressedImage = Image.open(
            buffer
        ).convert("RGB")

        return compressedImage


class GaussianBlur:
    """
    Apply Gaussian blur to a PIL image.
    """

    def __init__(self, radius):
        if radius <= 0:
            raise ValueError(
                "Blur radius must be greater than zero."
            )

        self.radius = radius

    def __call__(self, image):
        image = image.convert("RGB")

        return image.filter(
            ImageFilter.GaussianBlur(
                radius=self.radius,
            )
        )


class GaussianNoiseTensor:
    """
    Add Gaussian noise to a tensor image in [0, 1].

    This transform should be applied after ToTensor() and before Normalize().
    """

    def __init__(self, std):
        if std <= 0:
            raise ValueError(
                "Gaussian noise std must be greater than zero."
            )

        self.std = std

    def __call__(self, tensor):
        noise = torch.randn_like(
            tensor
        ) * self.std

        noisyTensor = tensor + noise

        return torch.clamp(
            noisyTensor,
            min=0.0,
            max=1.0,
        )


def getCorruptionConfig(corruptionName):
    """
    Return the configuration for one corruption condition.
    """

    if corruptionName not in CORRUPTION_CONFIGS:
        raise ValueError(
            "Unknown corruption condition: "
            f"{corruptionName}. Available conditions: "
            + ", ".join(
                CORRUPTION_CONFIGS.keys()
            )
        )

    return CORRUPTION_CONFIGS[
        corruptionName
    ]


def buildCorruptionTransform(corruptionName):
    """
    Build the evaluation transform for one corruption condition.

    The order is:

        PIL image
            ↓
        optional corruption
            ↓
        Resize to 224 x 224
            ↓
        ToTensor()
            ↓
        optional Gaussian noise
            ↓
        ImageNet normalization
    """

    config = getCorruptionConfig(
        corruptionName
    )

    transformSteps = []

    if config["type"] == "jpeg":
        transformSteps.append(
            JpegCompression(
                quality=config["quality"],
            )
        )

    elif config["type"] == "blur":
        transformSteps.append(
            GaussianBlur(
                radius=config["radius"],
            )
        )

    elif config["type"] == "clean":
        pass

    elif config["type"] == "noise":
        pass

    else:
        raise ValueError(
            "Unsupported corruption type: "
            f"{config['type']}"
        )

    transformSteps.extend([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    if config["type"] == "noise":
        transformSteps.append(
            GaussianNoiseTensor(
                std=config["std"],
            )
        )

    transformSteps.append(
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        )
    )

    return transforms.Compose(
        transformSteps
    )


def getAvailableCorruptions():
    """
    Return all supported corruption names.
    """

    return list(
        CORRUPTION_CONFIGS.keys()
    )