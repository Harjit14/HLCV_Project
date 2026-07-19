from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def buildAutocastContext(
    device: torch.device,
    useAmp: bool,
):
    """
    Return an AMP context on CUDA and an empty context elsewhere.

    Automatic mixed precision reduces GPU memory use and can speed up
    ViT training. It is disabled automatically on CPU.
    """

    if (
        useAmp
        and device.type == "cuda"
    ):
        return torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
        )

    return nullcontext()


def extractMetadataValue(
    metadataBatch: dict[str, Any],
    fieldName: str,
    sampleIndex: int,
):
    """
    Extract one sample's metadata value from a collated DataLoader batch.

    PyTorch's default collation converts a dictionary of sample strings
    into a dictionary containing lists or tuples of strings.
    """

    if fieldName not in metadataBatch:
        return ""

    values = metadataBatch[
        fieldName
    ]

    if torch.is_tensor(
        values
    ):
        value = values[
            sampleIndex
        ]

        if value.numel() == 1:
            return value.item()

        return (
            value
            .detach()
            .cpu()
            .tolist()
        )

    if isinstance(
        values,
        (list, tuple),
    ):
        return values[
            sampleIndex
        ]

    # This fallback handles metadata fields that were not expanded into
    # a sequence during collation.
    return values


def buildMetadataRecord(
    metadataBatch: dict[str, Any],
    sampleIndex: int,
) -> dict[str, Any]:
    """
    Convert one collated metadata item back into a normal dictionary.
    """

    return {
        fieldName: extractMetadataValue(
            metadataBatch=metadataBatch,
            fieldName=fieldName,
            sampleIndex=sampleIndex,
        )
        for fieldName in metadataBatch
    }


def calculateImageMetrics(
    trueLabels,
    predictedLabels,
    fakeProbabilities,
) -> dict[str, Any]:
    """
    Calculate real-versus-fake classification metrics.

    The fake class, label 1, is treated as the positive class.
    """

    yTrue = np.asarray(
        trueLabels,
        dtype=np.int64,
    )

    yPredicted = np.asarray(
        predictedLabels,
        dtype=np.int64,
    )

    yProbability = np.asarray(
        fakeProbabilities,
        dtype=np.float64,
    )

    if yTrue.ndim != 1:
        raise RuntimeError(
            "trueLabels must be one-dimensional."
        )

    if not (
        len(yTrue)
        == len(yPredicted)
        == len(yProbability)
    ):
        raise RuntimeError(
            "Image metric arrays have different lengths."
        )

    if len(yTrue) == 0:
        raise ValueError(
            "Cannot calculate image metrics from zero samples."
        )

    matrix = confusion_matrix(
        yTrue,
        yPredicted,
        labels=[
            0,
            1,
        ],
    )

    (
        trueNegative,
        falsePositive,
        falseNegative,
        truePositive,
    ) = matrix.ravel()

    bothClassesPresent = (
        np.unique(
            yTrue
        ).size
        == 2
    )

    realScores = yProbability[
        yTrue == 0
    ]

    fakeScores = yProbability[
        yTrue == 1
    ]

    return {
        "accuracy": float(
            accuracy_score(
                yTrue,
                yPredicted,
            )
        ),

        "balancedAccuracy": float(
            balanced_accuracy_score(
                yTrue,
                yPredicted,
            )
        ),

        "precision": float(
            precision_score(
                yTrue,
                yPredicted,
                pos_label=1,
                zero_division=0,
            )
        ),

        "fakeRecall": float(
            recall_score(
                yTrue,
                yPredicted,
                pos_label=1,
                zero_division=0,
            )
        ),

        "realRecall": float(
            recall_score(
                yTrue,
                yPredicted,
                pos_label=0,
                zero_division=0,
            )
        ),

        "f1": float(
            f1_score(
                yTrue,
                yPredicted,
                pos_label=1,
                zero_division=0,
            )
        ),

        "auroc": (
            float(
                roc_auc_score(
                    yTrue,
                    yProbability,
                )
            )
            if bothClassesPresent
            else None
        ),

        "averagePrecision": (
            float(
                average_precision_score(
                    yTrue,
                    yProbability,
                )
            )
            if bothClassesPresent
            else None
        ),

        "truePositive": int(
            truePositive
        ),

        "trueNegative": int(
            trueNegative
        ),

        "falsePositive": int(
            falsePositive
        ),

        "falseNegative": int(
            falseNegative
        ),

        "sampleCount": int(
            len(yTrue)
        ),

        "predictedFakeRate": float(
            yPredicted.mean()
        ),

        "meanRealScore": (
            float(
                realScores.mean()
            )
            if len(realScores) > 0
            else None
        ),

        "meanFakeScore": (
            float(
                fakeScores.mean()
            )
            if len(fakeScores) > 0
            else None
        ),
    }


def calculatePatchMetrics(
    patchTargets,
    patchProbabilities,
    targetThreshold: float = 0.01,
    predictionThreshold: float = 0.5,
) -> dict[str, Any]:
    """
    Calculate patch-level localization metrics.

    Soft mask targets are converted to binary targets only for metric
    calculation:

        target > targetThreshold
            means manipulated patch.

    The training loss still uses the original soft targets.
    """

    targets = np.asarray(
        patchTargets,
        dtype=np.float32,
    ).reshape(
        -1
    )

    probabilities = np.asarray(
        patchProbabilities,
        dtype=np.float32,
    ).reshape(
        -1
    )

    if len(targets) != len(
        probabilities
    ):
        raise RuntimeError(
            "Patch target and probability arrays have "
            "different lengths."
        )

    if len(targets) == 0:
        raise ValueError(
            "Cannot calculate patch metrics from zero patches."
        )

    binaryTargets = (
        targets
        > targetThreshold
    ).astype(
        np.int64
    )

    binaryPredictions = (
        probabilities
        >= predictionThreshold
    ).astype(
        np.int64
    )

    intersection = np.logical_and(
        binaryTargets == 1,
        binaryPredictions == 1,
    ).sum()

    union = np.logical_or(
        binaryTargets == 1,
        binaryPredictions == 1,
    ).sum()

    bothPatchClassesPresent = (
        np.unique(
            binaryTargets
        ).size
        == 2
    )

    return {
        "patchPrecision": float(
            precision_score(
                binaryTargets,
                binaryPredictions,
                pos_label=1,
                zero_division=0,
            )
        ),

        "patchRecall": float(
            recall_score(
                binaryTargets,
                binaryPredictions,
                pos_label=1,
                zero_division=0,
            )
        ),

        "patchF1": float(
            f1_score(
                binaryTargets,
                binaryPredictions,
                pos_label=1,
                zero_division=0,
            )
        ),

        "patchIoU": (
            float(
                intersection
                / union
            )
            if union > 0
            else 1.0
        ),

        "patchAuroc": (
            float(
                roc_auc_score(
                    binaryTargets,
                    probabilities,
                )
            )
            if bothPatchClassesPresent
            else None
        ),

        "patchAveragePrecision": (
            float(
                average_precision_score(
                    binaryTargets,
                    probabilities,
                )
            )
            if bothPatchClassesPresent
            else None
        ),

        "positivePatchRate": float(
            binaryTargets.mean()
        ),

        "predictedPositivePatchRate": float(
            binaryPredictions.mean()
        ),

        "patchCount": int(
            len(binaryTargets)
        ),
    }


def calculatePerImageLocalizationMetrics(
    patchTarget: torch.Tensor,
    patchProbability: torch.Tensor,
    targetThreshold: float = 0.01,
    predictionThreshold: float = 0.5,
) -> dict[str, float]:
    """
    Calculate Dice and IoU for one image's patch map.
    """

    binaryTarget = (
        patchTarget
        > targetThreshold
    )

    binaryPrediction = (
        patchProbability
        >= predictionThreshold
    )

    intersection = torch.logical_and(
        binaryTarget,
        binaryPrediction,
    ).sum().item()

    targetCount = binaryTarget.sum().item()

    predictionCount = (
        binaryPrediction
        .sum()
        .item()
    )

    union = torch.logical_or(
        binaryTarget,
        binaryPrediction,
    ).sum().item()

    denominator = (
        targetCount
        + predictionCount
    )

    dice = (
        2.0
        * intersection
        / denominator
        if denominator > 0
        else 1.0
    )

    iou = (
        intersection
        / union
        if union > 0
        else 1.0
    )

    return {
        "patchDice": float(
            dice
        ),

        "patchIoU": float(
            iou
        ),

        "targetPositivePatches": int(
            targetCount
        ),

        "predictedPositivePatches": int(
            predictionCount
        ),
    }


def runEpoch(
    model,
    loader,
    lossFunction,
    device: torch.device,
    optimizer=None,
    scaler=None,
    useAmp: bool = True,
    gradientClip: float | None = 1.0,
    collectPredictions: bool = False,
    collectPatchMaps: bool = False,
    patchTargetThreshold: float = 0.01,
    patchPredictionThreshold: float = 0.5,
    printEvery: int = 0,
) -> dict[str, Any]:
    """
    Run one complete training or evaluation epoch.

    Training mode is selected by passing an optimizer.

    Parameters
    ----------
    model:
        PatchAwareVitDetector.

    loader:
        DataLoader returning:

            images
            labels
            patchTargets
            metadata

    lossFunction:
        PatchAwareLoss.

    device:
        CPU or CUDA device.

    optimizer:
        Optimizer in training mode. Use None for evaluation.

    scaler:
        GradScaler used for CUDA mixed precision.

    useAmp:
        Enable CUDA mixed precision.

    gradientClip:
        Maximum gradient norm. Set to None or zero to disable.

    collectPredictions:
        Store one prediction dictionary per image.

    collectPatchMaps:
        Store patch probability, target, and attention maps.

        This should usually be False during training because saving every
        patch map consumes additional memory.

    printEvery:
        Print an intermediate loss every this many batches.

        Use zero to disable batch-level printing.

    Returns
    -------
    dict
        metrics
        predictions
        patchMaps
    """

    training = (
        optimizer is not None
    )

    if training:
        model.train(
            True
        )
    else:
        model.eval()

    totalLossValues = {
        "totalLoss": 0.0,
        "imageLoss": 0.0,
        "patchBceLoss": 0.0,
        "patchDiceLoss": 0.0,
        "attentionLoss": 0.0,
    }

    sampleCount = 0

    trueLabels = []

    predictedLabels = []

    fakeProbabilities = []

    allPatchTargets = []

    allPatchProbabilities = []

    fakePatchTargets = []

    fakePatchProbabilities = []

    attentionMassInsideMaskValues = []

    maximumPatchProbabilityValues = []

    topKPatchProbabilityValues = []

    predictionRecords = []

    patchMapRecords = []

    for batchIndex, batch in enumerate(
        loader,
        start=1,
    ):
        if (
            not isinstance(
                batch,
                (list, tuple),
            )
            or len(batch) != 4
        ):
            raise RuntimeError(
                "Expected each batch to contain:\n"
                "    images\n"
                "    labels\n"
                "    patchTargets\n"
                "    metadata"
            )

        (
            images,
            labels,
            patchTargets,
            metadataBatch,
        ) = batch

        images = images.to(
            device,
            non_blocking=True,
        )

        labels = labels.to(
            device,
            non_blocking=True,
        )

        patchTargets = patchTargets.to(
            device,
            non_blocking=True,
        )

        if training:
            optimizer.zero_grad(
                set_to_none=True
            )

        with torch.set_grad_enabled(
            training
        ):
            with buildAutocastContext(
                device=device,
                useAmp=useAmp,
            ):
                output = model(
                    images
                )

                losses = lossFunction(
                    imageLogits=(
                        output.imageLogits
                    ),

                    imageLabels=labels,

                    patchLogits=(
                        output.patchLogits
                    ),

                    patchProbabilities=(
                        output.patchProbabilities
                    ),

                    patchAttention=(
                        output.patchAttention
                    ),

                    patchTargets=patchTargets,
                )

            if training:
                scalerEnabled = (
                    scaler is not None
                    and scaler.is_enabled()
                )

                if scalerEnabled:
                    scaler.scale(
                        losses.totalLoss
                    ).backward()

                    # Gradients must be unscaled before clipping.
                    scaler.unscale_(
                        optimizer
                    )

                    if (
                        gradientClip is not None
                        and gradientClip > 0
                    ):
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(),
                            max_norm=gradientClip,
                        )

                    scaler.step(
                        optimizer
                    )

                    scaler.update()

                else:
                    losses.totalLoss.backward()

                    if (
                        gradientClip is not None
                        and gradientClip > 0
                    ):
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(),
                            max_norm=gradientClip,
                        )

                    optimizer.step()

        batchSize = int(
            labels.shape[0]
        )

        sampleCount += batchSize

        for lossName, lossTensor in [
            (
                "totalLoss",
                losses.totalLoss,
            ),
            (
                "imageLoss",
                losses.imageLoss,
            ),
            (
                "patchBceLoss",
                losses.patchBceLoss,
            ),
            (
                "patchDiceLoss",
                losses.patchDiceLoss,
            ),
            (
                "attentionLoss",
                losses.attentionLoss,
            ),
        ]:
            totalLossValues[
                lossName
            ] += (
                float(
                    lossTensor
                    .detach()
                    .item()
                )
                * batchSize
            )

        imageProbabilities = torch.softmax(
            output.imageLogits.detach(),
            dim=1,
        )

        imagePredictions = torch.argmax(
            output.imageLogits.detach(),
            dim=1,
        )

        labelsCpu = (
            labels
            .detach()
            .cpu()
        )

        predictionsCpu = (
            imagePredictions
            .detach()
            .cpu()
        )

        fakeProbabilitiesCpu = (
            imageProbabilities[
                :,
                1,
            ]
            .detach()
            .float()
            .cpu()
        )

        patchTargetsCpu = (
            patchTargets
            .detach()
            .float()
            .cpu()
        )

        patchProbabilitiesCpu = (
            output.patchProbabilities
            .detach()
            .float()
            .cpu()
        )

        patchAttentionCpu = (
            output.patchAttention
            .detach()
            .float()
            .cpu()
        )

        maximumPatchProbabilityCpu = (
            output.maximumPatchProbability
            .detach()
            .float()
            .cpu()
        )

        topKPatchProbabilityCpu = (
            output.topKPatchProbability
            .detach()
            .float()
            .cpu()
        )

        trueLabels.extend(
            labelsCpu.tolist()
        )

        predictedLabels.extend(
            predictionsCpu.tolist()
        )

        fakeProbabilities.extend(
            fakeProbabilitiesCpu.tolist()
        )

        allPatchTargets.append(
            patchTargetsCpu
        )

        allPatchProbabilities.append(
            patchProbabilitiesCpu
        )

        maximumPatchProbabilityValues.extend(
            maximumPatchProbabilityCpu.tolist()
        )

        topKPatchProbabilityValues.extend(
            topKPatchProbabilityCpu.tolist()
        )

        fakeImageMask = (
            labelsCpu == 1
        )

        if fakeImageMask.any():
            fakePatchTargets.append(
                patchTargetsCpu[
                    fakeImageMask
                ]
            )

            fakePatchProbabilities.append(
                patchProbabilitiesCpu[
                    fakeImageMask
                ]
            )

            binaryPatchMask = (
                patchTargetsCpu[
                    fakeImageMask
                ]
                > patchTargetThreshold
            ).float()

            fakeAttention = (
                patchAttentionCpu[
                    fakeImageMask
                ]
            )

            attentionMassInsideMask = (
                fakeAttention
                * binaryPatchMask
            ).sum(
                dim=1
            )

            attentionMassInsideMaskValues.extend(
                attentionMassInsideMask.tolist()
            )

        if (
            collectPredictions
            or collectPatchMaps
        ):
            (
                gridHeight,
                gridWidth,
            ) = output.patchGridSize

            for sampleIndex in range(
                batchSize
            ):
                metadataRecord = (
                    buildMetadataRecord(
                        metadataBatch=metadataBatch,
                        sampleIndex=sampleIndex,
                    )
                )

                localizationMetrics = (
                    calculatePerImageLocalizationMetrics(
                        patchTarget=(
                            patchTargetsCpu[
                                sampleIndex
                            ]
                        ),

                        patchProbability=(
                            patchProbabilitiesCpu[
                                sampleIndex
                            ]
                        ),

                        targetThreshold=(
                            patchTargetThreshold
                        ),

                        predictionThreshold=(
                            patchPredictionThreshold
                        ),
                    )
                )

                isFake = (
                    int(
                        labelsCpu[
                            sampleIndex
                        ].item()
                    )
                    == 1
                )

                if isFake:
                    binaryTarget = (
                        patchTargetsCpu[
                            sampleIndex
                        ]
                        > patchTargetThreshold
                    ).float()

                    attentionMassInside = float(
                        (
                            patchAttentionCpu[
                                sampleIndex
                            ]
                            * binaryTarget
                        )
                        .sum()
                        .item()
                    )

                else:
                    attentionMassInside = 0.0

                metadataRecord.update({
                    "trueLabel": int(
                        labelsCpu[
                            sampleIndex
                        ].item()
                    ),

                    "predictedLabel": int(
                        predictionsCpu[
                            sampleIndex
                        ].item()
                    ),

                    "fakeProbability": float(
                        fakeProbabilitiesCpu[
                            sampleIndex
                        ].item()
                    ),

                    "correct": int(
                        labelsCpu[
                            sampleIndex
                        ].item()
                        == predictionsCpu[
                            sampleIndex
                        ].item()
                    ),

                    "meanPatchProbability": float(
                        patchProbabilitiesCpu[
                            sampleIndex
                        ]
                        .mean()
                        .item()
                    ),

                    "maximumPatchProbability": float(
                        maximumPatchProbabilityCpu[
                            sampleIndex
                        ].item()
                    ),

                    "topKPatchProbability": float(
                        topKPatchProbabilityCpu[
                            sampleIndex
                        ].item()
                    ),

                    "attentionMassInsideMask": (
                        attentionMassInside
                    ),

                    "patchDice": (
                        localizationMetrics[
                            "patchDice"
                        ]
                    ),

                    "patchIoU": (
                        localizationMetrics[
                            "patchIoU"
                        ]
                    ),

                    "targetPositivePatches": (
                        localizationMetrics[
                            "targetPositivePatches"
                        ]
                    ),

                    "predictedPositivePatches": (
                        localizationMetrics[
                            "predictedPositivePatches"
                        ]
                    ),
                })

                if collectPredictions:
                    predictionRecords.append(
                        metadataRecord
                    )

                if collectPatchMaps:
                    patchMapRecords.append({
                        "imagePath": (
                            metadataRecord.get(
                                "imagePath",
                                "",
                            )
                        ),

                        "maskPath": (
                            metadataRecord.get(
                                "maskPath",
                                "",
                            )
                        ),

                        "originalId": (
                            metadataRecord.get(
                                "originalId",
                                "",
                            )
                        ),

                        "maskType": (
                            metadataRecord.get(
                                "maskType",
                                "",
                            )
                        ),

                        "variationId": (
                            metadataRecord.get(
                                "variationId",
                                "",
                            )
                        ),

                        "trueLabel": (
                            metadataRecord[
                                "trueLabel"
                            ]
                        ),

                        "predictedLabel": (
                            metadataRecord[
                                "predictedLabel"
                            ]
                        ),

                        "fakeProbability": (
                            metadataRecord[
                                "fakeProbability"
                            ]
                        ),

                        "patchGridHeight": int(
                            gridHeight
                        ),

                        "patchGridWidth": int(
                            gridWidth
                        ),

                        "patchProbabilityMap": (
                            patchProbabilitiesCpu[
                                sampleIndex
                            ]
                            .reshape(
                                gridHeight,
                                gridWidth,
                            )
                            .clone()
                        ),

                        "patchTargetMap": (
                            patchTargetsCpu[
                                sampleIndex
                            ]
                            .reshape(
                                gridHeight,
                                gridWidth,
                            )
                            .clone()
                        ),

                        "patchAttentionMap": (
                            patchAttentionCpu[
                                sampleIndex
                            ]
                            .reshape(
                                gridHeight,
                                gridWidth,
                            )
                            .clone()
                        ),
                    })

        if (
            printEvery > 0
            and batchIndex % printEvery == 0
        ):
            print(
                f"Batch {batchIndex:5d} | "
                f"Total loss: "
                f"{losses.totalLoss.item():.4f} | "
                f"Image: "
                f"{losses.imageLoss.item():.4f} | "
                f"Patch BCE: "
                f"{losses.patchBceLoss.item():.4f} | "
                f"Dice: "
                f"{losses.patchDiceLoss.item():.4f} | "
                f"Attention: "
                f"{losses.attentionLoss.item():.4f}"
            )

    if sampleCount == 0:
        raise RuntimeError(
            "The DataLoader produced zero samples."
        )

    imageMetrics = calculateImageMetrics(
        trueLabels=trueLabels,
        predictedLabels=predictedLabels,
        fakeProbabilities=fakeProbabilities,
    )

    patchTargetTensor = torch.cat(
        allPatchTargets,
        dim=0,
    )

    patchProbabilityTensor = torch.cat(
        allPatchProbabilities,
        dim=0,
    )

    allPatchMetrics = calculatePatchMetrics(
        patchTargets=(
            patchTargetTensor.numpy()
        ),

        patchProbabilities=(
            patchProbabilityTensor.numpy()
        ),

        targetThreshold=(
            patchTargetThreshold
        ),

        predictionThreshold=(
            patchPredictionThreshold
        ),
    )

    if fakePatchTargets:
        fakePatchTargetTensor = torch.cat(
            fakePatchTargets,
            dim=0,
        )

        fakePatchProbabilityTensor = torch.cat(
            fakePatchProbabilities,
            dim=0,
        )

        fakeOnlyPatchMetrics = (
            calculatePatchMetrics(
                patchTargets=(
                    fakePatchTargetTensor.numpy()
                ),

                patchProbabilities=(
                    fakePatchProbabilityTensor.numpy()
                ),

                targetThreshold=(
                    patchTargetThreshold
                ),

                predictionThreshold=(
                    patchPredictionThreshold
                ),
            )
        )

    else:
        fakeOnlyPatchMetrics = {}

    averageLosses = {
        lossName: (
            totalValue
            / sampleCount
        )
        for lossName, totalValue
        in totalLossValues.items()
    }

    metrics = {
        **averageLosses,

        **imageMetrics,

        **{
            f"all_{metricName}": metricValue
            for metricName, metricValue
            in allPatchMetrics.items()
        },

        **{
            f"fakeOnly_{metricName}": metricValue
            for metricName, metricValue
            in fakeOnlyPatchMetrics.items()
        },

        "meanAttentionMassInsideMask": (
            float(
                np.mean(
                    attentionMassInsideMaskValues
                )
            )
            if attentionMassInsideMaskValues
            else None
        ),

        "medianAttentionMassInsideMask": (
            float(
                np.median(
                    attentionMassInsideMaskValues
                )
            )
            if attentionMassInsideMaskValues
            else None
        ),

        "meanMaximumPatchProbability": (
            float(
                np.mean(
                    maximumPatchProbabilityValues
                )
            )
        ),

        "meanTopKPatchProbability": (
            float(
                np.mean(
                    topKPatchProbabilityValues
                )
            )
        ),
    }

    return {
        "metrics": metrics,

        "predictions": predictionRecords,

        "patchMaps": patchMapRecords,
    }


def trainOneEpoch(
    model,
    loader,
    lossFunction,
    optimizer,
    device: torch.device,
    scaler=None,
    useAmp: bool = True,
    gradientClip: float | None = 1.0,
    printEvery: int = 0,
) -> dict[str, Any]:
    """
    Training-mode wrapper around runEpoch().
    """

    return runEpoch(
        model=model,

        loader=loader,

        lossFunction=lossFunction,

        device=device,

        optimizer=optimizer,

        scaler=scaler,

        useAmp=useAmp,

        gradientClip=gradientClip,

        collectPredictions=False,

        collectPatchMaps=False,

        printEvery=printEvery,
    )


@torch.inference_mode()
def evaluateOneEpoch(
    model,
    loader,
    lossFunction,
    device: torch.device,
    useAmp: bool = True,
    collectPredictions: bool = False,
    collectPatchMaps: bool = False,
) -> dict[str, Any]:
    """
    Evaluation-mode wrapper around runEpoch().
    """

    return runEpoch(
        model=model,

        loader=loader,

        lossFunction=lossFunction,

        device=device,

        optimizer=None,

        scaler=None,

        useAmp=useAmp,

        gradientClip=None,

        collectPredictions=collectPredictions,

        collectPatchMaps=collectPatchMaps,

        printEvery=0,
    )


def formatMetric(
    value,
    digits: int = 4,
) -> str:
    """
    Format optional metric values for console output.
    """

    if value is None:
        return "n/a"

    return f"{float(value):.{digits}f}"


def printEpochMetrics(
    epoch: int,
    trainingMetrics: dict[str, Any],
    validationMetrics: dict[str, Any],
) -> None:
    """
    Print the most important training and validation metrics.
    """

    print("\n" + "=" * 100)

    print(
        f"EPOCH {epoch}"
    )

    print("=" * 100)

    print(
        "Training   | "
        f"Loss: "
        f"{formatMetric(trainingMetrics.get('totalLoss'))} | "
        f"Accuracy: "
        f"{formatMetric(trainingMetrics.get('accuracy'))} | "
        f"Balanced: "
        f"{formatMetric(trainingMetrics.get('balancedAccuracy'))} | "
        f"Fake recall: "
        f"{formatMetric(trainingMetrics.get('fakeRecall'))} | "
        f"AUROC: "
        f"{formatMetric(trainingMetrics.get('auroc'))}"
    )

    print(
        "Validation | "
        f"Loss: "
        f"{formatMetric(validationMetrics.get('totalLoss'))} | "
        f"Accuracy: "
        f"{formatMetric(validationMetrics.get('accuracy'))} | "
        f"Balanced: "
        f"{formatMetric(validationMetrics.get('balancedAccuracy'))} | "
        f"Fake recall: "
        f"{formatMetric(validationMetrics.get('fakeRecall'))} | "
        f"AUROC: "
        f"{formatMetric(validationMetrics.get('auroc'))}"
    )

    print(
        "Localization | "
        f"Fake-only patch AP: "
        f"{formatMetric(validationMetrics.get('fakeOnly_patchAveragePrecision'))} | "
        f"Fake-only patch IoU: "
        f"{formatMetric(validationMetrics.get('fakeOnly_patchIoU'))} | "
        f"Attention in mask: "
        f"{formatMetric(validationMetrics.get('meanAttentionMassInsideMask'))}"
    )

    print("=" * 100)