from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.local_detector.data import (
    buildSingleSplitLoader,
    prepareLocalDetectorSamples,
    printDatasetSummary,
    validateLoaderBatch,
)

from src.local_detector.engine import (
    evaluateOneEpoch,
)

from src.local_detector.losses import (
    PatchAwareLoss,
    printLossConfiguration,
)

from src.local_detector.model import (
    PatchAwareVitDetector,
    printModelSummary,
    smokeTestModel,
)

from src.local_detector.transforms import (
    buildEvaluationTransform,
)


def parseArguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a trained patch-aware DINO/MAE "
            "real-vs-inpainted image detector."
        )
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help=(
            "Path to bestModel.pth or another compatible "
            "local-detector checkpoint."
        ),
    )

    parser.add_argument(
        "--root",
        type=str,
        default=None,
        help=(
            "Dataset root containing orig, masks and fake folders. "
            "When omitted, the checkpoint root or automatic discovery "
            "is used."
        ),
    )

    parser.add_argument(
        "--fakeFolder",
        type=str,
        default=None,
        choices=[
            "ps-sp",
            "sd2-fr",
            "sdxl-fr",
            "sd2-sp",
        ],
        help=(
            "Fake-image folder to evaluate. When omitted, the value "
            "stored in the checkpoint is used."
        ),
    )

    parser.add_argument(
        "--split",
        type=str,
        default="testing",
        choices=[
            "validation",
            "testing",
        ],
        help="Dataset split to evaluate.",
    )

    parser.add_argument(
        "--batchSize",
        type=int,
        default=16,
        help="Evaluation batch size.",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help=(
            "DataLoader worker count. On Windows, begin with 0."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Evaluation seed. When omitted, the checkpoint training "
            "seed is used."
        ),
    )

    parser.add_argument(
        "--allowMetadataFallback",
        action="store_true",
        help=(
            "Allow filename-based metadata extraction when complete "
            "metadata are unavailable."
        ),
    )

    parser.add_argument(
        "--disableAmp",
        action="store_true",
        help="Disable CUDA automatic mixed precision.",
    )

    parser.add_argument(
        "--outputDirectory",
        type=str,
        default=None,
        help=(
            "Evaluation output directory. By default, results are "
            "stored under the checkpoint directory."
        ),
    )

    parser.add_argument(
        "--skipPatchMaps",
        action="store_true",
        help=(
            "Do not save patch probability, target and attention maps."
        ),
    )

    parser.add_argument(
        "--heatmapCount",
        type=int,
        default=20,
        help=(
            "Maximum number of qualitative heatmap figures to save. "
            "Use 0 to disable heatmap figure generation."
        ),
    )

    parser.add_argument(
        "--heatmapMode",
        type=str,
        default="errors",
        choices=[
            "errors",
            "fake",
            "all",
        ],
        help=(
            "Which samples should be prioritized for qualitative "
            "heatmaps."
        ),
    )

    return parser.parse_args()


def validateArguments(
    arguments: argparse.Namespace,
) -> None:
    if arguments.batchSize <= 0:
        raise ValueError(
            "batchSize must be greater than zero."
        )

    if arguments.workers < 0:
        raise ValueError(
            "workers cannot be negative."
        )

    if arguments.heatmapCount < 0:
        raise ValueError(
            "heatmapCount cannot be negative."
        )


def setRandomSeed(
    seed: int,
) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def makeJsonSafe(
    value,
):
    if isinstance(
        value,
        Path,
    ):
        return str(value)

    if isinstance(
        value,
        torch.device,
    ):
        return str(value)

    if torch.is_tensor(
        value
    ):
        if value.numel() == 1:
            return (
                value
                .detach()
                .cpu()
                .item()
            )

        return (
            value
            .detach()
            .cpu()
            .tolist()
        )

    if isinstance(
        value,
        np.generic,
    ):
        return value.item()

    if isinstance(
        value,
        dict,
    ):
        return {
            str(key): makeJsonSafe(item)
            for key, item in value.items()
        }

    if isinstance(
        value,
        (list, tuple, set),
    ):
        return [
            makeJsonSafe(item)
            for item in value
        ]

    if isinstance(
        value,
        (
            str,
            int,
            float,
            bool,
        ),
    ) or value is None:
        return value

    return str(value)


def saveJson(
    data,
    outputPath: str | Path,
) -> Path:
    outputPath = Path(outputPath)

    outputPath.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with outputPath.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            makeJsonSafe(data),
            handle,
            indent=2,
        )

    return outputPath


def loadCheckpoint(
    checkpointPath: str | Path,
    device: torch.device,
) -> dict[str, Any]:
    checkpointPath = Path(
        checkpointPath
    ).expanduser().resolve()

    if not checkpointPath.exists():
        raise FileNotFoundError(
            "Checkpoint does not exist:\n"
            f"{checkpointPath}"
        )

    try:
        checkpoint = torch.load(
            checkpointPath,
            map_location=device,
            weights_only=False,
        )

    except TypeError:
        # Compatibility with older PyTorch versions.
        checkpoint = torch.load(
            checkpointPath,
            map_location=device,
        )

    if not isinstance(
        checkpoint,
        dict,
    ):
        raise TypeError(
            "Checkpoint must contain a dictionary."
        )

    requiredKeys = [
        "modelStateDict",
        "modelConfig",
        "lossConfig",
    ]

    missingKeys = [
        key
        for key in requiredKeys
        if key not in checkpoint
    ]

    if missingKeys:
        raise KeyError(
            "Checkpoint is missing required fields:\n"
            + "\n".join(missingKeys)
        )

    return checkpoint


def determineEvaluationSeed(
    arguments: argparse.Namespace,
    checkpoint: dict[str, Any],
) -> int:
    if arguments.seed is not None:
        return int(arguments.seed)

    trainingArguments = checkpoint.get(
        "trainingArguments",
        {},
    )

    return int(
        trainingArguments.get(
            "seed",
            42,
        )
    )


def determineFakeFolder(
    arguments: argparse.Namespace,
    checkpoint: dict[str, Any],
) -> str:
    if arguments.fakeFolder is not None:
        return arguments.fakeFolder

    trainingArguments = checkpoint.get(
        "trainingArguments",
        {},
    )

    fakeFolder = trainingArguments.get(
        "fakeFolder"
    )

    if fakeFolder is None:
        raise ValueError(
            "The checkpoint does not contain fakeFolder.\n"
            "Pass --fakeFolder explicitly."
        )

    return str(fakeFolder)


def determineDatasetRoot(
    arguments: argparse.Namespace,
    checkpoint: dict[str, Any],
) -> str | None:
    """
    Use the explicit root first.

    Otherwise, use the checkpoint root only when it exists on the
    current machine. When the saved checkpoint path came from another
    machine, return None so data.py can search automatically.
    """

    if arguments.root is not None:
        return arguments.root

    checkpointRoot = checkpoint.get(
        "resolvedDatasetRoot"
    )

    if checkpointRoot:
        checkpointRootPath = Path(
            str(checkpointRoot)
        ).expanduser()

        if checkpointRootPath.exists():
            return str(
                checkpointRootPath.resolve()
            )

        print(
            "\nThe dataset root saved in the checkpoint "
            "does not exist on this machine:"
        )

        print(
            checkpointRootPath
        )

        print(
            "Automatic dataset discovery will be attempted."
        )

    return None


def determineBalancedSetting(
    checkpoint: dict[str, Any],
) -> bool:
    trainingArguments = checkpoint.get(
        "trainingArguments",
        {},
    )

    wasUnbalanced = bool(
        trainingArguments.get(
            "unbalanced",
            False,
        )
    )

    return not wasUnbalanced


def prepareOutputDirectory(
    arguments: argparse.Namespace,
    checkpointPath: Path,
) -> Path:
    if arguments.outputDirectory is not None:
        outputDirectory = Path(
            arguments.outputDirectory
        ).expanduser().resolve()

    else:
        splitName = arguments.split

        outputDirectory = (
            checkpointPath.parent
            / f"{splitName}_evaluation"
        )

    outputDirectory.mkdir(
        parents=True,
        exist_ok=True,
    )

    return outputDirectory


def buildModelFromCheckpoint(
    checkpoint: dict[str, Any],
    device: torch.device,
) -> PatchAwareVitDetector:
    modelConfig = checkpoint[
        "modelConfig"
    ]

    requiredConfiguration = [
        "backboneName",
        "inputSize",
        "numClasses",
        "hiddenDimension",
        "dropout",
        "attentionTemperature",
        "topKFraction",
        "unfreezeLastBlocks",
    ]

    missingConfiguration = [
        key
        for key in requiredConfiguration
        if key not in modelConfig
    ]

    if missingConfiguration:
        raise KeyError(
            "Checkpoint modelConfig is incomplete:\n"
            + "\n".join(
                missingConfiguration
            )
        )

    model = PatchAwareVitDetector(
        backboneName=modelConfig[
            "backboneName"
        ],

        inputSize=int(
            modelConfig[
                "inputSize"
            ]
        ),

        numClasses=int(
            modelConfig[
                "numClasses"
            ]
        ),

        hiddenDimension=int(
            modelConfig[
                "hiddenDimension"
            ]
        ),

        dropout=float(
            modelConfig[
                "dropout"
            ]
        ),

        attentionTemperature=float(
            modelConfig[
                "attentionTemperature"
            ]
        ),

        topKFraction=float(
            modelConfig[
                "topKFraction"
            ]
        ),

        # The checkpoint already contains the complete model weights.
        pretrained=False,

        unfreezeLastBlocks=int(
            modelConfig[
                "unfreezeLastBlocks"
            ]
        ),
    ).to(device)

    model.load_state_dict(
        checkpoint[
            "modelStateDict"
        ],
        strict=True,
    )

    model.eval()

    return model


def buildLossFromCheckpoint(
    checkpoint: dict[str, Any],
) -> PatchAwareLoss:
    lossConfig = checkpoint[
        "lossConfig"
    ]

    return PatchAwareLoss(
        patchLossWeight=float(
            lossConfig.get(
                "patchLossWeight",
                0.5,
            )
        ),

        diceLossWeight=float(
            lossConfig.get(
                "diceLossWeight",
                0.2,
            )
        ),

        attentionLossWeight=float(
            lossConfig.get(
                "attentionLossWeight",
                0.2,
            )
        ),

        positivePatchWeight=float(
            lossConfig.get(
                "positivePatchWeight",
                5.0,
            )
        ),

        attentionTargetThreshold=float(
            lossConfig.get(
                "attentionTargetThreshold",
                0.01,
            )
        ),
    )


def reorderPredictionColumns(
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    preferredColumns = [
        "datasetIndex",
        "imagePath",
        "maskPath",
        "originalId",
        "maskType",
        "variationId",
        "cropSize",
        "generator",
        "label",
        "trueLabel",
        "predictedLabel",
        "fakeProbability",
        "correct",
        "meanPatchProbability",
        "maximumPatchProbability",
        "topKPatchProbability",
        "attentionMassInsideMask",
        "patchDice",
        "patchIoU",
        "targetPositivePatches",
        "predictedPositivePatches",
    ]

    existingPreferredColumns = [
        column
        for column in preferredColumns
        if column in predictions.columns
    ]

    remainingColumns = [
        column
        for column in predictions.columns
        if column not in existingPreferredColumns
    ]

    return predictions[
        existingPreferredColumns
        + remainingColumns
    ]


def sanitizeFilename(
    value: str,
) -> str:
    sanitized = re.sub(
        r"[^a-zA-Z0-9._-]+",
        "_",
        str(value),
    ).strip("_")

    return sanitized or "sample"


def selectHeatmapRecords(
    patchMaps: list[dict[str, Any]],
    mode: str,
    count: int,
) -> list[dict[str, Any]]:
    if count <= 0:
        return []

    if mode == "errors":
        selected = [
            record
            for record in patchMaps
            if int(
                record["trueLabel"]
            )
            != int(
                record["predictedLabel"]
            )
        ]

        # Show the most confidently wrong samples first.
        selected = sorted(
            selected,
            key=lambda record: (
                (
                    float(
                        record[
                            "fakeProbability"
                        ]
                    )
                )
                if int(
                    record["trueLabel"]
                )
                == 0
                else (
                    1.0
                    - float(
                        record[
                            "fakeProbability"
                        ]
                    )
                )
            ),
            reverse=True,
        )

        # If there are no errors, fall back to fake images.
        if not selected:
            selected = [
                record
                for record in patchMaps
                if int(
                    record["trueLabel"]
                )
                == 1
            ]

    elif mode == "fake":
        selected = [
            record
            for record in patchMaps
            if int(
                record["trueLabel"]
            )
            == 1
        ]

        selected = sorted(
            selected,
            key=lambda record: float(
                record[
                    "fakeProbability"
                ]
            ),
        )

    elif mode == "all":
        selected = list(
            patchMaps
        )

    else:
        raise ValueError(
            f"Unsupported heatmap mode: {mode}"
        )

    return selected[
        :count
    ]


def tensorMapToNumpy(
    value,
) -> np.ndarray:
    if torch.is_tensor(
        value
    ):
        return (
            value
            .detach()
            .float()
            .cpu()
            .numpy()
        )

    return np.asarray(
        value,
        dtype=np.float32,
    )


def saveHeatmapFigure(
    record: dict[str, Any],
    outputPath: Path,
) -> bool:
    imagePath = Path(
        str(
            record.get(
                "imagePath",
                "",
            )
        )
    )

    if not imagePath.exists():
        print(
            "Skipping heatmap because the image path "
            "does not exist:"
        )

        print(
            imagePath
        )

        return False

    with Image.open(
        imagePath
    ) as openedImage:
        image = (
            openedImage
            .convert("RGB")
            .copy()
        )

    targetMap = tensorMapToNumpy(
        record[
            "patchTargetMap"
        ]
    )

    probabilityMap = tensorMapToNumpy(
        record[
            "patchProbabilityMap"
        ]
    )

    attentionMap = tensorMapToNumpy(
        record[
            "patchAttentionMap"
        ]
    )

    figure, axes = plt.subplots(
        1,
        4,
        figsize=(
            16,
            4,
        ),
    )

    axes[0].imshow(
        image
    )

    axes[0].set_title(
        "Input image"
    )

    axes[1].imshow(
        targetMap,
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )

    axes[1].set_title(
        "Ground-truth patch mask"
    )

    axes[2].imshow(
        probabilityMap,
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )

    axes[2].set_title(
        "Predicted patch probability"
    )

    axes[3].imshow(
        attentionMap,
        interpolation="nearest",
    )

    axes[3].set_title(
        "Patch attention"
    )

    for axis in axes:
        axis.axis(
            "off"
        )

    figure.suptitle(
        "True label: "
        f"{record['trueLabel']} | "
        "Prediction: "
        f"{record['predictedLabel']} | "
        "Fake probability: "
        f"{float(record['fakeProbability']):.4f}"
    )

    figure.tight_layout()

    outputPath.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        outputPath,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

    return True


def saveHeatmapFigures(
    patchMaps: list[dict[str, Any]],
    outputDirectory: Path,
    mode: str,
    count: int,
) -> int:
    selectedRecords = selectHeatmapRecords(
        patchMaps=patchMaps,
        mode=mode,
        count=count,
    )

    heatmapDirectory = (
        outputDirectory
        / "heatmaps"
    )

    savedCount = 0

    for index, record in enumerate(
        selectedRecords
    ):
        originalId = record.get(
            "originalId",
            index,
        )

        filename = (
            f"{index:03d}_"
            f"{sanitizeFilename(originalId)}_"
            f"true{record['trueLabel']}_"
            f"pred{record['predictedLabel']}.png"
        )

        saved = saveHeatmapFigure(
            record=record,
            outputPath=(
                heatmapDirectory
                / filename
            ),
        )

        if saved:
            savedCount += 1

    return savedCount


def printEvaluationSummary(
    metrics: dict[str, Any],
    outputDirectory: Path,
) -> None:
    print("\n" + "=" * 100)
    print("PATCH-AWARE EVALUATION RESULTS")
    print("=" * 100)

    print(
        f"Accuracy                  : "
        f"{metrics['accuracy']:.4f}"
    )

    print(
        f"Balanced accuracy         : "
        f"{metrics['balancedAccuracy']:.4f}"
    )

    print(
        f"Precision                 : "
        f"{metrics['precision']:.4f}"
    )

    print(
        f"Fake recall               : "
        f"{metrics['fakeRecall']:.4f}"
    )

    print(
        f"Real recall               : "
        f"{metrics['realRecall']:.4f}"
    )

    print(
        f"F1                        : "
        f"{metrics['f1']:.4f}"
    )

    print(
        f"AUROC                     : "
        f"{metrics['auroc']:.4f}"
        if metrics.get(
            "auroc"
        )
        is not None
        else "AUROC                     : n/a"
    )

    print(
        f"Average precision         : "
        f"{metrics['averagePrecision']:.4f}"
        if metrics.get(
            "averagePrecision"
        )
        is not None
        else "Average precision         : n/a"
    )

    print(
        f"Fake-only patch AP        : "
        f"{metrics['fakeOnly_patchAveragePrecision']:.4f}"
        if metrics.get(
            "fakeOnly_patchAveragePrecision"
        )
        is not None
        else "Fake-only patch AP        : n/a"
    )

    print(
        f"Fake-only patch IoU       : "
        f"{metrics['fakeOnly_patchIoU']:.4f}"
        if metrics.get(
            "fakeOnly_patchIoU"
        )
        is not None
        else "Fake-only patch IoU       : n/a"
    )

    print(
        f"Attention inside mask     : "
        f"{metrics['meanAttentionMassInsideMask']:.4f}"
        if metrics.get(
            "meanAttentionMassInsideMask"
        )
        is not None
        else "Attention inside mask     : n/a"
    )

    print(
        f"Output directory          : "
        f"{outputDirectory}"
    )

    print("=" * 100)


def main() -> None:
    arguments = parseArguments()

    validateArguments(
        arguments
    )

    checkpointPath = (
        Path(
            arguments.checkpoint
        )
        .expanduser()
        .resolve()
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    checkpoint = loadCheckpoint(
        checkpointPath=checkpointPath,
        device=device,
    )

    seed = determineEvaluationSeed(
        arguments=arguments,
        checkpoint=checkpoint,
    )

    setRandomSeed(
        seed
    )

    fakeFolder = determineFakeFolder(
        arguments=arguments,
        checkpoint=checkpoint,
    )

    rootPath = determineDatasetRoot(
        arguments=arguments,
        checkpoint=checkpoint,
    )

    balanced = determineBalancedSetting(
        checkpoint
    )

    useAmp = (
        not arguments.disableAmp
        and device.type == "cuda"
    )

    outputDirectory = prepareOutputDirectory(
        arguments=arguments,
        checkpointPath=checkpointPath,
    )

    print("\n" + "=" * 100)
    print("PATCH-AWARE LOCAL DETECTOR EVALUATION")
    print("=" * 100)

    print(
        f"Checkpoint                : "
        f"{checkpointPath}"
    )

    print(
        f"Device                    : "
        f"{device}"
    )

    print(
        f"Automatic mixed precision : "
        f"{useAmp}"
    )

    print(
        f"Fake pipeline             : "
        f"{fakeFolder}"
    )

    print(
        f"Evaluation split          : "
        f"{arguments.split}"
    )

    print(
        f"Output directory          : "
        f"{outputDirectory}"
    )

    print("=" * 100)

    model = buildModelFromCheckpoint(
        checkpoint=checkpoint,
        device=device,
    )

    printModelSummary(
        model
    )

    smokeTestModel(
        model=model,
        device=device,
        batchSize=2,
    )

    lossFunction = buildLossFromCheckpoint(
        checkpoint
    )

    printLossConfiguration(
        lossFunction
    )

    evaluationTransform = buildEvaluationTransform(
        inputSize=model.inputSize,
        corruption="clean",
    )

    (
        samplesBySplit,
        countsBySplit,
        datasetInfo,
        resolvedRoot,
    ) = prepareLocalDetectorSamples(
        fakeFolder=fakeFolder,
        seed=seed,
        balanced=balanced,
        rootPath=rootPath,
        allowMetadataFallback=(
            arguments.allowMetadataFallback
        ),
    )

    printDatasetSummary(
        samplesBySplit=samplesBySplit,
        patchGridSize=model.patchGridSize,
    )

    _, evaluationLoader = buildSingleSplitLoader(
        samples=samplesBySplit[
            arguments.split
        ],
        transform=evaluationTransform,
        patchGridSize=model.patchGridSize,
        batchSize=arguments.batchSize,
        workers=arguments.workers,
        seed=seed,
    )

    validateLoaderBatch(
        loader=evaluationLoader,
        expectedPatchCount=model.patchCount,
    )

    collectPatchMaps = (
        not arguments.skipPatchMaps
        or arguments.heatmapCount > 0
    )

    evaluationResult = evaluateOneEpoch(
        model=model,
        loader=evaluationLoader,
        lossFunction=lossFunction,
        device=device,
        useAmp=useAmp,
        collectPredictions=True,
        collectPatchMaps=collectPatchMaps,
    )

    metrics = evaluationResult[
        "metrics"
    ]

    predictionRecords = evaluationResult[
        "predictions"
    ]

    patchMaps = evaluationResult[
        "patchMaps"
    ]

    if not predictionRecords:
        raise RuntimeError(
            "Evaluation returned no prediction records."
        )

    predictions = pd.DataFrame(
        predictionRecords
    )

    predictions = reorderPredictionColumns(
        predictions
    )

    splitPrefix = (
        "test"
        if arguments.split == "testing"
        else "validation"
    )

    metricsPath = (
        outputDirectory
        / f"{splitPrefix}Metrics.json"
    )

    predictionsPath = (
        outputDirectory
        / "predictions.csv"
    )

    patchMapsPath = (
        outputDirectory
        / "patchMaps.pt"
    )

    evaluationConfigPath = (
        outputDirectory
        / "evaluationConfig.json"
    )

    saveJson(
        metrics,
        metricsPath,
    )

    predictions.to_csv(
        predictionsPath,
        index=False,
    )

    if not arguments.skipPatchMaps:
        torch.save(
            patchMaps,
            patchMapsPath,
        )

    savedHeatmapCount = 0

    if (
        arguments.heatmapCount > 0
        and patchMaps
    ):
        savedHeatmapCount = saveHeatmapFigures(
            patchMaps=patchMaps,
            outputDirectory=outputDirectory,
            mode=arguments.heatmapMode,
            count=arguments.heatmapCount,
        )

    evaluationConfig = {
        "checkpoint": str(
            checkpointPath
        ),

        "datasetRoot": str(
            resolvedRoot
        ),

        "fakeFolder": fakeFolder,

        "split": arguments.split,

        "seed": seed,

        "balanced": balanced,

        "batchSize": arguments.batchSize,

        "workers": arguments.workers,

        "device": str(
            device
        ),

        "ampEnabled": useAmp,

        "modelConfig": checkpoint[
            "modelConfig"
        ],

        "lossConfig": checkpoint[
            "lossConfig"
        ],

        "sampleCounts": makeJsonSafe(
            countsBySplit
        ),

        "datasetInfo": makeJsonSafe(
            datasetInfo
        ),

        "predictionCount": len(
            predictionRecords
        ),

        "patchMapsSaved": (
            not arguments.skipPatchMaps
        ),

        "heatmapMode": arguments.heatmapMode,

        "heatmapCountRequested": (
            arguments.heatmapCount
        ),

        "heatmapCountSaved": (
            savedHeatmapCount
        ),
    }

    saveJson(
        evaluationConfig,
        evaluationConfigPath,
    )

    printEvaluationSummary(
        metrics=metrics,
        outputDirectory=outputDirectory,
    )

    print(
        f"Metrics                   : "
        f"{metricsPath}"
    )

    print(
        f"Predictions               : "
        f"{predictionsPath}"
    )

    if not arguments.skipPatchMaps:
        print(
            f"Patch maps                : "
            f"{patchMapsPath}"
        )

    print(
        f"Heatmaps saved            : "
        f"{savedHeatmapCount}"
    )

    print(
        f"Evaluation configuration  : "
        f"{evaluationConfigPath}"
    )


if __name__ == "__main__":
    main()