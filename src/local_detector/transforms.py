from __future__ import annotations

from io import BytesIO
import random

import torch
from PIL import Image, ImageFilter
from torchvision.transforms import ColorJitter, InterpolationMode
from torchvision.transforms import functional as TF


IMAGENET_MEAN = (
    0.485,
    0.456,
    0.406,
)

IMAGENET_STD = (
    0.229,
    0.224,
    0.225,
)


SUPPORTED_CORRUPTIONS = {
    "clean",
    "jpeg",
    "blur",
    "gaussian_noise",
}


class PairedImageMaskTransform:
    """
    Apply aligned preprocessing to an image and its manipulation mask.

    Geometric transformations such as resizing and horizontal flipping
    are applied identically to both the image and the mask.

    Image corruptions are applied only to the image. The mask remains a
    clean ground-truth localization target.

    Parameters
    ----------
    inputSize:
        Final square image size expected by the ViT.

        For the initial experiment:

            inputSize = 224

    training:
        If True, training augmentations such as horizontal flipping and
        optional mild colour jitter are enabled.

    horizontalFlipProbability:
        Probability of horizontally flipping both image and mask.

    mildColorJitter:
        Strength of optional training-only colour jitter.

        For forensic detection, aggressive colour augmentation may remove
        useful artifacts. Therefore the default is zero.

    corruption:
        Evaluation corruption:

            clean
            jpeg
            blur
            gaussian_noise

    jpegQuality:
        JPEG quality used when corruption="jpeg".

    blurRadius:
        Gaussian-blur radius used when corruption="blur".

    noiseStd:
        Gaussian-noise standard deviation in the [0, 1] image-tensor
        range.

    mean:
        Image-normalization mean.

    std:
        Image-normalization standard deviation.
    """

    def __init__(
        self,
        inputSize: int = 224,
        training: bool = False,
        horizontalFlipProbability: float = 0.5,
        mildColorJitter: float = 0.0,
        corruption: str = "clean",
        jpegQuality: int = 70,
        blurRadius: float = 1.5,
        noiseStd: float = 0.05,
        mean: tuple[float, float, float] = IMAGENET_MEAN,
        std: tuple[float, float, float] = IMAGENET_STD,
    ):
        if inputSize <= 0:
            raise ValueError(
                "inputSize must be greater than zero."
            )

        if not 0.0 <= horizontalFlipProbability <= 1.0:
            raise ValueError(
                "horizontalFlipProbability must be in [0, 1]."
            )

        if mildColorJitter < 0:
            raise ValueError(
                "mildColorJitter cannot be negative."
            )

        if not 1 <= jpegQuality <= 100:
            raise ValueError(
                "jpegQuality must be in [1, 100]."
            )

        if blurRadius < 0:
            raise ValueError(
                "blurRadius cannot be negative."
            )

        if noiseStd < 0:
            raise ValueError(
                "noiseStd cannot be negative."
            )

        normalizedCorruption = normalizeCorruptionName(
            corruption
        )

        self.inputSize = int(
            inputSize
        )

        self.training = bool(
            training
        )

        self.horizontalFlipProbability = float(
            horizontalFlipProbability
        )

        self.corruption = normalizedCorruption

        self.jpegQuality = int(
            jpegQuality
        )

        self.blurRadius = float(
            blurRadius
        )

        self.noiseStd = float(
            noiseStd
        )

        self.mean = tuple(
            float(value)
            for value in mean
        )

        self.std = tuple(
            float(value)
            for value in std
        )

        self.colorJitter = (
            ColorJitter(
                brightness=mildColorJitter,
                contrast=mildColorJitter,
                saturation=mildColorJitter,
                hue=min(
                    mildColorJitter,
                    0.02,
                ),
            )
            if (
                self.training
                and mildColorJitter > 0
            )
            else None
        )

    def applyPillowCorruption(
        self,
        image: Image.Image,
    ) -> Image.Image:
        """
        Apply corruptions that operate naturally on a PIL image.

        Gaussian noise is handled later in tensor space.
        """

        if self.corruption == "clean":
            return image

        if self.corruption == "jpeg":
            buffer = BytesIO()

            image.save(
                buffer,
                format="JPEG",
                quality=self.jpegQuality,
            )

            buffer.seek(0)

            with Image.open(
                buffer
            ) as compressedImage:
                result = (
                    compressedImage
                    .convert("RGB")
                    .copy()
                )

            buffer.close()

            return result

        if self.corruption == "blur":
            return image.filter(
                ImageFilter.GaussianBlur(
                    radius=self.blurRadius
                )
            )

        if self.corruption == "gaussian_noise":
            # Gaussian noise is applied after ToTensor().
            return image

        raise RuntimeError(
            "Unexpected corruption value: "
            f"{self.corruption}"
        )

    def applyAlignedGeometry(
        self,
        image: Image.Image,
        mask: Image.Image,
    ) -> tuple[Image.Image, Image.Image]:
        """
        Apply identical geometric operations to image and mask.
        """

        image = TF.resize(
            image,
            [
                self.inputSize,
                self.inputSize,
            ],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )

        mask = TF.resize(
            mask,
            [
                self.inputSize,
                self.inputSize,
            ],
            interpolation=InterpolationMode.NEAREST,
        )

        shouldFlip = (
            self.training
            and random.random()
            < self.horizontalFlipProbability
        )

        if shouldFlip:
            image = TF.hflip(
                image
            )

            mask = TF.hflip(
                mask
            )

        return (
            image,
            mask,
        )

    def applyTensorCorruption(
        self,
        imageTensor: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply corruptions defined in the [0, 1] tensor range.
        """

        if (
            self.corruption
            == "gaussian_noise"
            and self.noiseStd > 0
        ):
            noise = torch.randn_like(
                imageTensor
            ) * self.noiseStd

            imageTensor = torch.clamp(
                imageTensor + noise,
                min=0.0,
                max=1.0,
            )

        return imageTensor

    def __call__(
        self,
        image: Image.Image,
        mask: Image.Image,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Transform one image-mask pair.

        Returns
        -------
        tuple
            imageTensor:
                Float tensor with shape:

                    [3, inputSize, inputSize]

                The tensor is normalized using ImageNet statistics.

            maskTensor:
                Binary float tensor with shape:

                    [1, inputSize, inputSize]

                Values:
                    0 = authentic pixel
                    1 = manipulated pixel
        """

        if not isinstance(
            image,
            Image.Image,
        ):
            raise TypeError(
                "image must be a PIL.Image.Image."
            )

        if not isinstance(
            mask,
            Image.Image,
        ):
            raise TypeError(
                "mask must be a PIL.Image.Image."
            )

        image = image.convert(
            "RGB"
        )

        mask = mask.convert(
            "L"
        )

        image = self.applyPillowCorruption(
            image
        )

        (
            image,
            mask,
        ) = self.applyAlignedGeometry(
            image=image,
            mask=mask,
        )

        if self.colorJitter is not None:
            image = self.colorJitter(
                image
            )

        imageTensor = TF.to_tensor(
            image
        )

        imageTensor = self.applyTensorCorruption(
            imageTensor
        )

        imageTensor = TF.normalize(
            imageTensor,
            mean=self.mean,
            std=self.std,
        )

        maskTensor = TF.to_tensor(
            mask
        )

        # The saved masks can contain values other than exactly 0 and 255.
        # Any non-zero mask pixel is treated as manipulated.
        maskTensor = (
            maskTensor > 0
        ).float()

        validateTransformedPair(
            imageTensor=imageTensor,
            maskTensor=maskTensor,
            expectedSize=self.inputSize,
        )

        return (
            imageTensor,
            maskTensor,
        )


def normalizeCorruptionName(
    corruption: str,
) -> str:
    """
    Normalize corruption aliases.
    """

    normalizedName = (
        corruption
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )

    aliases = {
        "clean": "clean",
        "none": "clean",
        "original": "clean",

        "jpeg": "jpeg",
        "jpg": "jpeg",
        "compression": "jpeg",

        "blur": "blur",
        "gaussian_blur": "blur",

        "noise": "gaussian_noise",
        "gaussian": "gaussian_noise",
        "gaussian_noise": "gaussian_noise",
    }

    if normalizedName not in aliases:
        raise ValueError(
            f"Unsupported corruption: {corruption!r}. "
            f"Available corruptions: "
            f"{sorted(SUPPORTED_CORRUPTIONS)}"
        )

    return aliases[
        normalizedName
    ]


def validateTransformedPair(
    imageTensor: torch.Tensor,
    maskTensor: torch.Tensor,
    expectedSize: int,
) -> None:
    """
    Validate image and mask tensors after preprocessing.
    """

    if not torch.is_tensor(
        imageTensor
    ):
        raise TypeError(
            "imageTensor must be a torch.Tensor."
        )

    if not torch.is_tensor(
        maskTensor
    ):
        raise TypeError(
            "maskTensor must be a torch.Tensor."
        )

    expectedImageShape = (
        3,
        expectedSize,
        expectedSize,
    )

    expectedMaskShape = (
        1,
        expectedSize,
        expectedSize,
    )

    if (
        tuple(imageTensor.shape)
        != expectedImageShape
    ):
        raise RuntimeError(
            "Unexpected transformed image shape.\n"
            f"Expected: {expectedImageShape}\n"
            f"Received: {tuple(imageTensor.shape)}"
        )

    if (
        tuple(maskTensor.shape)
        != expectedMaskShape
    ):
        raise RuntimeError(
            "Unexpected transformed mask shape.\n"
            f"Expected: {expectedMaskShape}\n"
            f"Received: {tuple(maskTensor.shape)}"
        )

    if not torch.isfinite(
        imageTensor
    ).all():
        raise RuntimeError(
            "The transformed image contains NaN or infinity."
        )

    if not torch.isfinite(
        maskTensor
    ).all():
        raise RuntimeError(
            "The transformed mask contains NaN or infinity."
        )

    uniqueMaskValues = set(
        maskTensor.unique().tolist()
    )

    if not uniqueMaskValues.issubset(
        {
            0.0,
            1.0,
        }
    ):
        raise RuntimeError(
            "The transformed mask is not binary.\n"
            f"Values: {sorted(uniqueMaskValues)}"
        )


def buildTrainingTransform(
    inputSize: int = 224,
    horizontalFlipProbability: float = 0.5,
    mildColorJitter: float = 0.0,
) -> PairedImageMaskTransform:
    """
    Build the default aligned training transform.

    Colour jitter remains disabled by default because strong photometric
    augmentation can erase weak forensic artifacts.
    """

    return PairedImageMaskTransform(
        inputSize=inputSize,
        training=True,
        horizontalFlipProbability=(
            horizontalFlipProbability
        ),
        mildColorJitter=mildColorJitter,
        corruption="clean",
    )


def buildEvaluationTransform(
    inputSize: int = 224,
    corruption: str = "clean",
    jpegQuality: int = 70,
    blurRadius: float = 1.5,
    noiseStd: float = 0.05,
) -> PairedImageMaskTransform:
    """
    Build a deterministic validation, testing, or robustness transform.
    """

    return PairedImageMaskTransform(
        inputSize=inputSize,
        training=False,
        horizontalFlipProbability=0.0,
        mildColorJitter=0.0,
        corruption=corruption,
        jpegQuality=jpegQuality,
        blurRadius=blurRadius,
        noiseStd=noiseStd,
    )