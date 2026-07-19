from __future__ import annotations

from dataclasses import dataclass
import math

import timm
import torch
from torch import nn


# Official timm checkpoints available through the Hugging Face Hub.
BACKBONE_MODELS = {
    "dino": (
        "hf_hub:timm/"
        "vit_base_patch16_224.dino"
    ),

    "mae": (
        "hf_hub:timm/"
        "vit_base_patch16_224.mae"
    ),
}


@dataclass
class LocalDetectorOutput:
    """
    Structured output returned by PatchAwareVitDetector.

    imageLogits:
        Image-level real/fake logits with shape:

            [batchSize, 2]

    patchLogits:
        Manipulation logits for every ViT patch:

            [batchSize, patchCount]

    patchProbabilities:
        Sigmoid probabilities derived from patchLogits.

    patchAttention:
        Attention distribution used to aggregate suspicious local
        features. Values sum to one across the patches.

    maximumPatchProbability:
        Maximum manipulation probability in each image:

            [batchSize]

    topKPatchProbability:
        Mean probability among the most suspicious patches:

            [batchSize]

    patchGridSize:
        Spatial patch-grid dimensions:

            (gridHeight, gridWidth)
    """

    imageLogits: torch.Tensor

    patchLogits: torch.Tensor

    patchProbabilities: torch.Tensor

    patchAttention: torch.Tensor

    maximumPatchProbability: torch.Tensor

    topKPatchProbability: torch.Tensor

    patchGridSize: tuple[int, int]


def normalizeBackboneName(
    backboneName: str,
) -> str:
    """
    Normalize supported DINO and MAE backbone aliases.
    """

    normalizedName = (
        backboneName
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )

    aliases = {
        "dino": "dino",
        "dino_vitb16": "dino",
        "dino_vit_b16": "dino",

        "mae": "mae",
        "mae_vitb16": "mae",
        "mae_vit_b16": "mae",
    }

    if normalizedName not in aliases:
        raise ValueError(
            f"Unsupported backbone: {backboneName!r}.\n"
            f"Available backbones: "
            f"{sorted(BACKBONE_MODELS)}"
        )

    return aliases[
        normalizedName
    ]


def createBackbone(
    backboneName: str,
    inputSize: int,
    pretrained: bool,
):
    """
    Create a pretrained DINO or MAE ViT backbone.

    Parameters
    ----------
    backboneName:
        dino or mae

    inputSize:
        Square input resolution.

        The initial experiment should use:

            inputSize = 224

    pretrained:
        Whether to download/load pretrained model weights.
    """

    normalizedName = normalizeBackboneName(
        backboneName
    )

    modelName = BACKBONE_MODELS[
        normalizedName
    ]

    try:
        backbone = timm.create_model(
            modelName,
            pretrained=pretrained,

            # The original classification head is not required.
            num_classes=0,

            # Keep the input-size setting explicit.
            img_size=inputSize,
        )

    except Exception as error:
        raise RuntimeError(
            "Could not create the pretrained backbone.\n"
            f"Backbone       : {normalizedName}\n"
            f"Model name     : {modelName}\n"
            f"Input size     : {inputSize}\n"
            f"Pretrained     : {pretrained}\n\n"
            "Check that timm and huggingface_hub are installed "
            "and that the machine has internet access for the "
            "initial checkpoint download."
        ) from error

    return (
        normalizedName,
        modelName,
        backbone,
    )


def getPatchSize(
    backbone: nn.Module,
) -> tuple[int, int]:
    """
    Read the backbone patch dimensions.
    """

    if not hasattr(
        backbone,
        "patch_embed",
    ):
        raise RuntimeError(
            "The backbone does not expose patch_embed."
        )

    patchSize = backbone.patch_embed.patch_size

    if isinstance(
        patchSize,
        tuple,
    ):
        if len(patchSize) != 2:
            raise RuntimeError(
                "Unexpected patch-size tuple."
            )

        return (
            int(patchSize[0]),
            int(patchSize[1]),
        )

    patchSize = int(
        patchSize
    )

    return (
        patchSize,
        patchSize,
    )


def calculatePatchGridSize(
    inputSize: int,
    patchSize: tuple[int, int],
) -> tuple[int, int]:
    """
    Calculate the patch grid from the input and patch dimensions.
    """

    patchHeight, patchWidth = patchSize

    if (
        inputSize % patchHeight != 0
        or inputSize % patchWidth != 0
    ):
        raise ValueError(
            "The input size must be divisible by the patch size.\n"
            f"Input size : {inputSize}\n"
            f"Patch size : {patchSize}"
        )

    return (
        inputSize // patchHeight,
        inputSize // patchWidth,
    )


class PatchAwareVitDetector(nn.Module):
    """
    Patch-aware real-vs-inpainted image detector.

    The detector contains two related prediction tasks:

    1. Image-level classification:
           real or fake

    2. Patch-level localization:
           authentic or manipulated patch

    The ViT produces:

        CLS token:
            global image representation

        Patch tokens:
            local representations for every 16 x 16 region

    The patch head predicts a manipulation score for each patch. These
    scores produce an attention distribution used to create a local
    suspicious-region feature.

    The final image classifier receives:

        CLS feature
        local attention-weighted feature
        maximum patch probability
        top-k mean patch probability

    This makes the image decision explicitly sensitive to small local
    suspicious regions instead of relying only on one global vector.
    """

    def __init__(
        self,
        backboneName: str,
        inputSize: int = 224,
        numClasses: int = 2,
        hiddenDimension: int = 256,
        dropout: float = 0.3,
        attentionTemperature: float = 0.15,
        topKFraction: float = 0.05,
        pretrained: bool = True,
        unfreezeLastBlocks: int = 0,
    ):
        super().__init__()

        if inputSize <= 0:
            raise ValueError(
                "inputSize must be greater than zero."
            )

        if numClasses != 2:
            raise ValueError(
                "This pipeline expects two classes:\n"
                "    0 = real\n"
                "    1 = fake"
            )

        if hiddenDimension <= 0:
            raise ValueError(
                "hiddenDimension must be greater than zero."
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                "dropout must satisfy 0 <= dropout < 1."
            )

        if attentionTemperature <= 0:
            raise ValueError(
                "attentionTemperature must be positive."
            )

        if not 0.0 < topKFraction <= 1.0:
            raise ValueError(
                "topKFraction must satisfy "
                "0 < topKFraction <= 1."
            )

        if unfreezeLastBlocks < 0:
            raise ValueError(
                "unfreezeLastBlocks cannot be negative."
            )

        (
            normalizedBackboneName,
            modelName,
            backbone,
        ) = createBackbone(
            backboneName=backboneName,
            inputSize=inputSize,
            pretrained=pretrained,
        )

        self.backboneName = (
            normalizedBackboneName
        )

        self.modelName = modelName

        self.backbone = backbone

        self.inputSize = int(
            inputSize
        )

        self.numClasses = int(
            numClasses
        )

        self.hiddenDimension = int(
            hiddenDimension
        )

        self.dropout = float(
            dropout
        )

        self.attentionTemperature = float(
            attentionTemperature
        )

        self.topKFraction = float(
            topKFraction
        )

        self.unfreezeLastBlocks = int(
            unfreezeLastBlocks
        )

        if not hasattr(
            self.backbone,
            "num_features",
        ):
            raise RuntimeError(
                "The backbone does not expose num_features."
            )

        self.featureDimension = int(
            self.backbone.num_features
        )

        self.patchSize = getPatchSize(
            self.backbone
        )

        self.patchGridSize = (
            calculatePatchGridSize(
                inputSize=self.inputSize,
                patchSize=self.patchSize,
            )
        )

        self.patchCount = (
            self.patchGridSize[0]
            * self.patchGridSize[1]
        )

        self.numPrefixTokens = int(
            getattr(
                self.backbone,
                "num_prefix_tokens",
                1,
            )
        )

        if self.numPrefixTokens < 1:
            raise RuntimeError(
                "The selected backbone does not expose "
                "a CLS or prefix token."
            )

        # --------------------------------------------------------------
        # Patch-level manipulation classifier
        # --------------------------------------------------------------

        self.patchHead = nn.Sequential(
            nn.LayerNorm(
                self.featureDimension
            ),

            nn.Linear(
                self.featureDimension,
                self.hiddenDimension,
            ),

            nn.GELU(),

            nn.Dropout(
                self.dropout
            ),

            nn.Linear(
                self.hiddenDimension,
                1,
            ),
        )

        # --------------------------------------------------------------
        # Image-level classifier input
        #
        # CLS feature:
        #     featureDimension
        #
        # Local feature:
        #     featureDimension
        #
        # Maximum patch probability:
        #     1
        #
        # Top-k mean patch probability:
        #     1
        # --------------------------------------------------------------

        imageFeatureDimension = (
            self.featureDimension * 2
            + 2
        )

        self.imageHead = nn.Sequential(
            nn.LayerNorm(
                imageFeatureDimension
            ),

            nn.Linear(
                imageFeatureDimension,
                self.hiddenDimension,
            ),

            nn.GELU(),

            nn.Dropout(
                self.dropout
            ),

            nn.Linear(
                self.hiddenDimension,
                self.numClasses,
            ),
        )

        self.configureBackboneTraining(
            unfreezeLastBlocks=(
                self.unfreezeLastBlocks
            )
        )

    def configureBackboneTraining(
        self,
        unfreezeLastBlocks: int,
    ) -> None:
        """
        Freeze the complete backbone, then optionally unfreeze only the
        final transformer blocks and final normalization layer.

        Examples
        --------
        unfreezeLastBlocks = 0:
            Complete backbone frozen.

        unfreezeLastBlocks = 2:
            Final two transformer blocks trainable.
        """

        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

        if unfreezeLastBlocks == 0:
            return

        if not hasattr(
            self.backbone,
            "blocks",
        ):
            raise RuntimeError(
                "The selected backbone does not expose "
                "transformer blocks."
            )

        blockCount = len(
            self.backbone.blocks
        )

        if unfreezeLastBlocks > blockCount:
            raise ValueError(
                "The requested number of trainable blocks "
                "exceeds the model depth.\n"
                f"Requested : {unfreezeLastBlocks}\n"
                f"Available : {blockCount}"
            )

        for block in self.backbone.blocks[
            -unfreezeLastBlocks:
        ]:
            for parameter in block.parameters():
                parameter.requires_grad = True

        if hasattr(
            self.backbone,
            "norm",
        ):
            for parameter in (
                self.backbone
                .norm
                .parameters()
            ):
                parameter.requires_grad = True

    def train(
        self,
        mode: bool = True,
    ):
        """
        Preserve deterministic behaviour in frozen transformer blocks.

        When the backbone is fully frozen, it remains in evaluation mode
        even while the patch and image heads are training.

        When final blocks are unfrozen, only those blocks and the final
        normalization layer are returned to training mode.
        """

        super().train(
            mode
        )

        if not mode:
            return self

        self.backbone.eval()

        if self.unfreezeLastBlocks > 0:
            for block in self.backbone.blocks[
                -self.unfreezeLastBlocks:
            ]:
                block.train(
                    True
                )

            if hasattr(
                self.backbone,
                "norm",
            ):
                self.backbone.norm.train(
                    True
                )

        return self

    def extractTokens(
        self,
        images: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        tuple[int, int],
    ]:
        """
        Run the ViT and separate the global and local tokens.

        Returns
        -------
        tuple
            clsToken:
                [batchSize, featureDimension]

            patchTokens:
                [batchSize, patchCount, featureDimension]

            patchGridSize:
                (gridHeight, gridWidth)
        """

        if not torch.is_tensor(
            images
        ):
            raise TypeError(
                "images must be a torch.Tensor."
            )

        if images.ndim != 4:
            raise RuntimeError(
                "Expected images with shape "
                "[batchSize, channels, height, width], "
                f"received {tuple(images.shape)}."
            )

        (
            batchSize,
            channelCount,
            imageHeight,
            imageWidth,
        ) = images.shape

        if channelCount != 3:
            raise RuntimeError(
                "Expected three-channel RGB images."
            )

        if (
            imageHeight != self.inputSize
            or imageWidth != self.inputSize
        ):
            raise RuntimeError(
                "Unexpected image resolution.\n"
                f"Expected : "
                f"{self.inputSize} x {self.inputSize}\n"
                f"Received : "
                f"{imageHeight} x {imageWidth}"
            )

        tokens = self.backbone.forward_features(
            images
        )

        # Some timm architectures may return a dictionary.
        if isinstance(
            tokens,
            dict,
        ):
            selectedTensor = None

            for candidateName in [
                "x",
                "last_hidden_state",
                "features",
            ]:
                if candidateName in tokens:
                    selectedTensor = tokens[
                        candidateName
                    ]

                    break

            if selectedTensor is None:
                raise RuntimeError(
                    "forward_features returned a dictionary "
                    "without a recognized token tensor.\n"
                    f"Keys: {list(tokens)}"
                )

            tokens = selectedTensor

        if not torch.is_tensor(
            tokens
        ):
            raise TypeError(
                "forward_features did not return "
                "a tensor."
            )

        if tokens.ndim != 3:
            raise RuntimeError(
                "Expected ViT tokens with shape "
                "[batchSize, tokenCount, featureDimension], "
                f"received {tuple(tokens.shape)}."
            )

        if tokens.shape[0] != batchSize:
            raise RuntimeError(
                "Token batch size does not match "
                "the image batch size."
            )

        clsToken = tokens[
            :,
            0,
        ]

        patchTokens = tokens[
            :,
            self.numPrefixTokens:,
        ]

        if (
            patchTokens.shape[1]
            != self.patchCount
        ):
            raise RuntimeError(
                "Unexpected patch-token count.\n"
                f"Expected : {self.patchCount}\n"
                f"Received : {patchTokens.shape[1]}\n"
                f"Prefix tokens: {self.numPrefixTokens}"
            )

        if (
            patchTokens.shape[2]
            != self.featureDimension
        ):
            raise RuntimeError(
                "Unexpected patch-token feature dimension.\n"
                f"Expected : {self.featureDimension}\n"
                f"Received : {patchTokens.shape[2]}"
            )

        return (
            clsToken,
            patchTokens,
            self.patchGridSize,
        )

    def calculateTopKSummary(
        self,
        patchProbabilities: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
    ]:
        """
        Calculate maximum and top-k mean patch probabilities.

        These values provide a direct image-level signal that a small
        number of patches may be strongly suspicious.
        """

        if patchProbabilities.ndim != 2:
            raise RuntimeError(
                "Expected patch probabilities with shape "
                "[batchSize, patchCount]."
            )

        patchCount = int(
            patchProbabilities.shape[1]
        )

        topKCount = max(
            1,
            int(
                math.ceil(
                    patchCount
                    * self.topKFraction
                )
            ),
        )

        topKValues = torch.topk(
            patchProbabilities,
            k=topKCount,
            dim=1,
            largest=True,
            sorted=False,
        ).values

        topKMean = topKValues.mean(
            dim=1
        )

        maximumProbability = (
            patchProbabilities
            .max(
                dim=1
            )
            .values
        )

        return (
            maximumProbability,
            topKMean,
        )

    def forward(
        self,
        images: torch.Tensor,
    ) -> LocalDetectorOutput:
        """
        Run image-level classification and patch-level localization.
        """

        (
            clsToken,
            patchTokens,
            patchGridSize,
        ) = self.extractTokens(
            images
        )

        # --------------------------------------------------------------
        # Patch manipulation predictions
        # --------------------------------------------------------------

        patchLogits = (
            self.patchHead(
                patchTokens
            )
            .squeeze(
                dim=-1
            )
        )

        patchProbabilities = torch.sigmoid(
            patchLogits
        )

        # --------------------------------------------------------------
        # Differentiable suspicious-region attention
        #
        # A low temperature creates a more concentrated distribution.
        # --------------------------------------------------------------

        patchAttention = torch.softmax(
            patchLogits
            / self.attentionTemperature,
            dim=1,
        )

        localFeature = torch.sum(
            patchAttention.unsqueeze(
                dim=-1
            )
            * patchTokens,
            dim=1,
        )

        (
            maximumPatchProbability,
            topKPatchProbability,
        ) = self.calculateTopKSummary(
            patchProbabilities
        )

        # --------------------------------------------------------------
        # Combine global and local evidence
        # --------------------------------------------------------------

        combinedFeature = torch.cat(
            [
                clsToken,

                localFeature,

                maximumPatchProbability.unsqueeze(
                    dim=1
                ),

                topKPatchProbability.unsqueeze(
                    dim=1
                ),
            ],
            dim=1,
        )

        imageLogits = self.imageHead(
            combinedFeature
        )

        return LocalDetectorOutput(
            imageLogits=imageLogits,

            patchLogits=patchLogits,

            patchProbabilities=(
                patchProbabilities
            ),

            patchAttention=patchAttention,

            maximumPatchProbability=(
                maximumPatchProbability
            ),

            topKPatchProbability=(
                topKPatchProbability
            ),

            patchGridSize=patchGridSize,
        )


def countParameters(
    model: nn.Module,
) -> dict[str, int]:
    """
    Count total, trainable, and frozen model parameters.
    """

    totalParameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainableParameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return {
        "total": int(
            totalParameters
        ),

        "trainable": int(
            trainableParameters
        ),

        "frozen": int(
            totalParameters
            - trainableParameters
        ),
    }


def buildOptimizerParameterGroups(
    model: PatchAwareVitDetector,
    headLearningRate: float,
    backboneLearningRate: float,
):
    """
    Create separate optimizer groups for:

        patch/image heads
        optionally unfrozen backbone blocks
    """

    if headLearningRate <= 0:
        raise ValueError(
            "headLearningRate must be positive."
        )

    if backboneLearningRate <= 0:
        raise ValueError(
            "backboneLearningRate must be positive."
        )

    headParameters = [
        parameter
        for module in [
            model.patchHead,
            model.imageHead,
        ]
        for parameter in module.parameters()
        if parameter.requires_grad
    ]

    backboneParameters = [
        parameter
        for parameter in model.backbone.parameters()
        if parameter.requires_grad
    ]

    if not headParameters:
        raise RuntimeError(
            "No trainable head parameters were found."
        )

    parameterGroups = [
        {
            "params": headParameters,

            "lr": headLearningRate,

            "groupName": "heads",
        },
    ]

    if backboneParameters:
        parameterGroups.append({
            "params": backboneParameters,

            "lr": backboneLearningRate,

            "groupName": "backbone",
        })

    return parameterGroups


def printModelSummary(
    model: PatchAwareVitDetector,
) -> None:
    """
    Print the local detector configuration.
    """

    parameterCounts = countParameters(
        model
    )

    print("\n" + "=" * 88)
    print("PATCH-AWARE VIT DETECTOR")
    print("=" * 88)

    print(
        f"Backbone                  : "
        f"{model.backboneName}"
    )

    print(
        f"Model checkpoint          : "
        f"{model.modelName}"
    )

    print(
        f"Input size                : "
        f"{model.inputSize} x {model.inputSize}"
    )

    print(
        f"Patch size                : "
        f"{model.patchSize[0]} x {model.patchSize[1]}"
    )

    print(
        f"Patch grid                : "
        f"{model.patchGridSize[0]} x "
        f"{model.patchGridSize[1]}"
    )

    print(
        f"Patch count               : "
        f"{model.patchCount}"
    )

    print(
        f"Feature dimension         : "
        f"{model.featureDimension}"
    )

    print(
        f"Attention temperature     : "
        f"{model.attentionTemperature}"
    )

    print(
        f"Top-k fraction            : "
        f"{model.topKFraction}"
    )

    print(
        f"Unfrozen final blocks     : "
        f"{model.unfreezeLastBlocks}"
    )

    print(
        f"Total parameters          : "
        f"{parameterCounts['total']:,}"
    )

    print(
        f"Trainable parameters      : "
        f"{parameterCounts['trainable']:,}"
    )

    print(
        f"Frozen parameters         : "
        f"{parameterCounts['frozen']:,}"
    )

    print("=" * 88)


@torch.inference_mode()
def smokeTestModel(
    model: PatchAwareVitDetector,
    device: torch.device,
    batchSize: int = 2,
) -> None:
    """
    Run a synthetic forward pass before beginning expensive training.
    """

    if batchSize <= 0:
        raise ValueError(
            "batchSize must be positive."
        )

    originalTrainingMode = (
        model.training
    )

    model.eval()

    testImages = torch.randn(
        batchSize,
        3,
        model.inputSize,
        model.inputSize,
        device=device,
    )

    output = model(
        testImages
    )

    expectedImageShape = (
        batchSize,
        model.numClasses,
    )

    expectedPatchShape = (
        batchSize,
        model.patchCount,
    )

    if (
        tuple(output.imageLogits.shape)
        != expectedImageShape
    ):
        raise RuntimeError(
            "Unexpected image-logit shape.\n"
            f"Expected : {expectedImageShape}\n"
            f"Received : "
            f"{tuple(output.imageLogits.shape)}"
        )

    for tensorName, tensor in [
        (
            "patchLogits",
            output.patchLogits,
        ),

        (
            "patchProbabilities",
            output.patchProbabilities,
        ),

        (
            "patchAttention",
            output.patchAttention,
        ),
    ]:
        if (
            tuple(tensor.shape)
            != expectedPatchShape
        ):
            raise RuntimeError(
                f"Unexpected {tensorName} shape.\n"
                f"Expected : {expectedPatchShape}\n"
                f"Received : {tuple(tensor.shape)}"
            )

    attentionSums = (
        output.patchAttention
        .sum(
            dim=1
        )
    )

    if not torch.allclose(
        attentionSums,
        torch.ones_like(
            attentionSums
        ),
        atol=1e-5,
    ):
        raise RuntimeError(
            "Patch attention does not sum to one."
        )

    if originalTrainingMode:
        model.train(
            True
        )

    print("\n" + "=" * 88)
    print("MODEL SMOKE TEST PASSED")
    print("=" * 88)

    print(
        f"Image-logit shape         : "
        f"{tuple(output.imageLogits.shape)}"
    )

    print(
        f"Patch-logit shape         : "
        f"{tuple(output.patchLogits.shape)}"
    )

    print(
        f"Patch grid                : "
        f"{output.patchGridSize}"
    )

    print(
        f"Maximum patch scores      : "
        f"{tuple(output.maximumPatchProbability.shape)}"
    )

    print(
        f"Top-k patch scores        : "
        f"{tuple(output.topKPatchProbability.shape)}"
    )

    print("=" * 88)