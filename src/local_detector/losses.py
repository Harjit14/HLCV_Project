from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class DetectorLossOutput:
    """
    Loss values returned by PatchAwareLoss.

    totalLoss:
        Complete optimization objective.

    imageLoss:
        Real-versus-fake image classification loss.

    patchBceLoss:
        Weighted patch-level binary cross-entropy.

    patchDiceLoss:
        Soft Dice loss between patch probabilities and patch targets.

    attentionLoss:
        Penalty when patch attention lies outside the manipulated region.
    """

    totalLoss: torch.Tensor

    imageLoss: torch.Tensor

    patchBceLoss: torch.Tensor

    patchDiceLoss: torch.Tensor

    attentionLoss: torch.Tensor


class PatchAwareLoss(nn.Module):
    """
    Joint image-classification and manipulation-localization loss.

    The image classifier predicts:

        0 = real
        1 = fake

    The patch classifier predicts a manipulation probability for every
    ViT patch.

    Parameters
    ----------
    patchLossWeight:
        Weight applied to patch-level weighted BCE.

    diceLossWeight:
        Weight applied to patch-level Dice loss.

    attentionLossWeight:
        Weight applied to attention-inside-mask guidance.

    positivePatchWeight:
        Additional weight assigned to manipulated patches.

        Patch supervision is highly imbalanced because most patches are
        authentic. For example, only 5 out of 196 patches may overlap a
        Photoshop edit.

    attentionTargetThreshold:
        Minimum mask fraction required for a patch to be considered part
        of the manipulated region for attention guidance.

    epsilon:
        Numerical-stability constant.
    """

    def __init__(
        self,
        patchLossWeight: float = 0.5,
        diceLossWeight: float = 0.2,
        attentionLossWeight: float = 0.2,
        positivePatchWeight: float = 5.0,
        attentionTargetThreshold: float = 0.01,
        epsilon: float = 1e-6,
    ):
        super().__init__()

        if patchLossWeight < 0:
            raise ValueError(
                "patchLossWeight cannot be negative."
            )

        if diceLossWeight < 0:
            raise ValueError(
                "diceLossWeight cannot be negative."
            )

        if attentionLossWeight < 0:
            raise ValueError(
                "attentionLossWeight cannot be negative."
            )

        if positivePatchWeight < 0:
            raise ValueError(
                "positivePatchWeight cannot be negative."
            )

        if not 0.0 <= attentionTargetThreshold <= 1.0:
            raise ValueError(
                "attentionTargetThreshold must be in [0, 1]."
            )

        if epsilon <= 0:
            raise ValueError(
                "epsilon must be positive."
            )

        self.patchLossWeight = float(
            patchLossWeight
        )

        self.diceLossWeight = float(
            diceLossWeight
        )

        self.attentionLossWeight = float(
            attentionLossWeight
        )

        self.positivePatchWeight = float(
            positivePatchWeight
        )

        self.attentionTargetThreshold = float(
            attentionTargetThreshold
        )

        self.epsilon = float(
            epsilon
        )

    def validateInputs(
        self,
        imageLogits: torch.Tensor,
        imageLabels: torch.Tensor,
        patchLogits: torch.Tensor,
        patchProbabilities: torch.Tensor,
        patchAttention: torch.Tensor,
        patchTargets: torch.Tensor,
    ) -> None:
        """
        Validate all tensors before calculating the loss.
        """

        if imageLogits.ndim != 2:
            raise RuntimeError(
                "imageLogits must have shape "
                "[batchSize, classCount].\n"
                f"Received: {tuple(imageLogits.shape)}"
            )

        if imageLogits.shape[1] != 2:
            raise RuntimeError(
                "imageLogits must contain two classes."
            )

        if imageLabels.ndim != 1:
            raise RuntimeError(
                "imageLabels must have shape [batchSize].\n"
                f"Received: {tuple(imageLabels.shape)}"
            )

        if patchLogits.ndim != 2:
            raise RuntimeError(
                "patchLogits must have shape "
                "[batchSize, patchCount].\n"
                f"Received: {tuple(patchLogits.shape)}"
            )

        if patchTargets.ndim != 2:
            raise RuntimeError(
                "patchTargets must have shape "
                "[batchSize, patchCount].\n"
                f"Received: {tuple(patchTargets.shape)}"
            )

        expectedPatchShape = tuple(
            patchLogits.shape
        )

        for tensorName, tensor in [
            (
                "patchProbabilities",
                patchProbabilities,
            ),
            (
                "patchAttention",
                patchAttention,
            ),
            (
                "patchTargets",
                patchTargets,
            ),
        ]:
            if tuple(tensor.shape) != expectedPatchShape:
                raise RuntimeError(
                    f"{tensorName} shape does not match "
                    "patchLogits.\n"
                    f"Expected: {expectedPatchShape}\n"
                    f"Received: {tuple(tensor.shape)}"
                )

        batchSize = imageLabels.shape[0]

        if imageLogits.shape[0] != batchSize:
            raise RuntimeError(
                "Image-logit and label batch sizes differ."
            )

        if patchLogits.shape[0] != batchSize:
            raise RuntimeError(
                "Patch-logit and label batch sizes differ."
            )

        if not torch.isfinite(
            imageLogits
        ).all():
            raise RuntimeError(
                "imageLogits contain NaN or infinity."
            )

        if not torch.isfinite(
            patchLogits
        ).all():
            raise RuntimeError(
                "patchLogits contain NaN or infinity."
            )

        if not torch.isfinite(
            patchTargets
        ).all():
            raise RuntimeError(
                "patchTargets contain NaN or infinity."
            )

        minimumTarget = patchTargets.min().item()
        maximumTarget = patchTargets.max().item()

        if (
            minimumTarget < 0.0
            or maximumTarget > 1.0
        ):
            raise RuntimeError(
                "patchTargets must be in [0, 1].\n"
                f"Minimum: {minimumTarget}\n"
                f"Maximum: {maximumTarget}"
            )

        uniqueLabels = set(
            imageLabels.detach().unique().tolist()
        )

        if not uniqueLabels.issubset(
            {
                0,
                1,
            }
        ):
            raise RuntimeError(
                "imageLabels must contain only 0 and 1.\n"
                f"Received labels: {sorted(uniqueLabels)}"
            )

    def calculatePatchBceLoss(
        self,
        patchLogits: torch.Tensor,
        patchTargets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Calculate weighted patch-level binary cross-entropy.

        Manipulated patches receive more weight because positive patches
        are much rarer than authentic patches.

        Soft patch targets are preserved. A target of 0.25 means that
        approximately 25% of the corresponding patch overlaps the mask.
        """

        elementLoss = (
            F.binary_cross_entropy_with_logits(
                patchLogits,
                patchTargets,
                reduction="none",
            )
        )

        patchWeights = (
            1.0
            + self.positivePatchWeight
            * patchTargets
        )

        weightedLoss = (
            elementLoss
            * patchWeights
        )

        # Divide by the total weight instead of taking an unnormalized
        # weighted mean. This prevents the overall loss magnitude from
        # changing drastically when mask sizes differ between batches.
        return (
            weightedLoss.sum()
            / patchWeights.sum().clamp_min(
                self.epsilon
            )
        )

    def calculateDiceLoss(
        self,
        patchProbabilities: torch.Tensor,
        patchTargets: torch.Tensor,
        imageLabels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Calculate soft Dice loss for fake images.

        Real images are excluded because their patch targets are entirely
        zero. Patch BCE already trains real images to produce low patch
        probabilities.
        """

        fakeImageMask = (
            imageLabels == 1
        )

        if not fakeImageMask.any():
            # Return a differentiable zero on the correct device.
            return (
                patchProbabilities.sum()
                * 0.0
            )

        fakeProbabilities = patchProbabilities[
            fakeImageMask
        ]

        fakeTargets = patchTargets[
            fakeImageMask
        ]

        intersection = (
            fakeProbabilities
            * fakeTargets
        ).sum(
            dim=1
        )

        probabilityMass = (
            fakeProbabilities.sum(
                dim=1
            )
        )

        targetMass = (
            fakeTargets.sum(
                dim=1
            )
        )

        diceScore = (
            2.0 * intersection
            + self.epsilon
        ) / (
            probabilityMass
            + targetMass
            + self.epsilon
        )

        return (
            1.0 - diceScore
        ).mean()

    def calculateAttentionLoss(
        self,
        patchAttention: torch.Tensor,
        patchTargets: torch.Tensor,
        imageLabels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encourage attention to lie inside the manipulated region.

        The model's patch attention sums to one for every image.

        For a fake image, the energy inside the mask is:

            sum(attention_i)
            for all manipulated patches i

        A good attention map places this value close to one.

        The loss is:

            -log(attention mass inside mask)

        Real images are excluded because they do not have a manipulated
        region in which attention could be placed.
        """

        fakeImageMask = (
            imageLabels == 1
        )

        if not fakeImageMask.any():
            return (
                patchAttention.sum()
                * 0.0
            )

        fakeAttention = patchAttention[
            fakeImageMask
        ]

        fakeTargets = patchTargets[
            fakeImageMask
        ]

        binaryManipulationMask = (
            fakeTargets
            > self.attentionTargetThreshold
        ).float()

        positivePatchCounts = (
            binaryManipulationMask.sum(
                dim=1
            )
        )

        if (
            positivePatchCounts <= 0
        ).any():
            raise RuntimeError(
                "At least one fake image has no positive patch "
                "for attention guidance.\n"
                "Check mask loading, resizing, and "
                "attentionTargetThreshold."
            )

        attentionMassInsideMask = (
            fakeAttention
            * binaryManipulationMask
        ).sum(
            dim=1
        )

        attentionMassInsideMask = (
            attentionMassInsideMask.clamp(
                min=self.epsilon,
                max=1.0,
            )
        )

        return (
            -torch.log(
                attentionMassInsideMask
            )
        ).mean()

    def forward(
        self,
        imageLogits: torch.Tensor,
        imageLabels: torch.Tensor,
        patchLogits: torch.Tensor,
        patchProbabilities: torch.Tensor,
        patchAttention: torch.Tensor,
        patchTargets: torch.Tensor,
    ) -> DetectorLossOutput:
        """
        Calculate the complete patch-aware training objective.
        """

        patchTargets = patchTargets.float()

        imageLabels = imageLabels.long()

        self.validateInputs(
            imageLogits=imageLogits,
            imageLabels=imageLabels,
            patchLogits=patchLogits,
            patchProbabilities=patchProbabilities,
            patchAttention=patchAttention,
            patchTargets=patchTargets,
        )

        imageLoss = F.cross_entropy(
            imageLogits,
            imageLabels,
        )

        patchBceLoss = self.calculatePatchBceLoss(
            patchLogits=patchLogits,
            patchTargets=patchTargets,
        )

        patchDiceLoss = self.calculateDiceLoss(
            patchProbabilities=patchProbabilities,
            patchTargets=patchTargets,
            imageLabels=imageLabels,
        )

        attentionLoss = self.calculateAttentionLoss(
            patchAttention=patchAttention,
            patchTargets=patchTargets,
            imageLabels=imageLabels,
        )

        totalLoss = (
            imageLoss
            + self.patchLossWeight
            * patchBceLoss
            + self.diceLossWeight
            * patchDiceLoss
            + self.attentionLossWeight
            * attentionLoss
        )

        if not torch.isfinite(
            totalLoss
        ):
            raise RuntimeError(
                "The total training loss is NaN or infinity.\n"
                f"Image loss    : {imageLoss.item()}\n"
                f"Patch BCE     : {patchBceLoss.item()}\n"
                f"Patch Dice    : {patchDiceLoss.item()}\n"
                f"Attention loss: {attentionLoss.item()}"
            )

        return DetectorLossOutput(
            totalLoss=totalLoss,
            imageLoss=imageLoss,
            patchBceLoss=patchBceLoss,
            patchDiceLoss=patchDiceLoss,
            attentionLoss=attentionLoss,
        )


def printLossConfiguration(
    lossFunction: PatchAwareLoss,
) -> None:
    """
    Print the loss hyperparameters used in the experiment.
    """

    print("\n" + "=" * 88)
    print("PATCH-AWARE LOSS CONFIGURATION")
    print("=" * 88)

    print(
        f"Patch BCE weight          : "
        f"{lossFunction.patchLossWeight}"
    )

    print(
        f"Dice-loss weight          : "
        f"{lossFunction.diceLossWeight}"
    )

    print(
        f"Attention-loss weight     : "
        f"{lossFunction.attentionLossWeight}"
    )

    print(
        f"Positive-patch weight     : "
        f"{lossFunction.positivePatchWeight}"
    )

    print(
        f"Attention target threshold: "
        f"{lossFunction.attentionTargetThreshold}"
    )

    print("=" * 88)