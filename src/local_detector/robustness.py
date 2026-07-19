from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    balanced_accuracy_score,
)

from src.local_detector.data import (
    buildSingleSplitLoader,
    prepareLocalDetectorSamples,
    printDatasetSummary,
    validateLoaderBatch,
)

from src.local_detector.engine import (
    evaluateOneEpoch,
)

from src.local_detector.evaluate import (
    buildLossFromCheckpoint,
    buildModelFromCheckpoint,
    determineBalancedSetting,
    determineDatasetRoot,
    determineEvaluationSeed,
    determineFakeFolder,
    loadCheckpoint,
    makeJsonSafe,
    saveJson,
    setRandomSeed,
)

from src.local_detector.losses import (
    printLossConfiguration,
)

from src.local_detector.model import (
    printModelSummary,
    smokeTestModel,
)

from src.local_detector.transforms import (
    buildEvaluationTransform,
)


def parseArguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a patch-aware DINO/MAE detector under "
            "JPEG compression, blur, and Gaussian noise."
        )
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help=(
            "Path to the trained local-detector checkpoint, "
            "normally bestModel.pth."
        ),
    )

    parser.add_argument(
        "--root",
        type=str,
        default=None,
        help=(
            "Dataset root containing orig, masks, and fake folders. "
            "When omitted, the checkpoint path or automatic discovery "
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
            "Fake-image pipeline to evaluate. When omitted, the value "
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
        help="Dataset split used for robustness evaluation.",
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
            "DataLoader worker count. On Windows, start with 0."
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
            "Directory for robustness outputs. By default, results are "
            "saved beside the checkpoint."
        ),
    )

    # ------------------------------------------------------------------
    # JPEG settings
    # ------------------------------------------------------------------

    parser.add_argument(
        "--jpegQualities",
        type=str,
        default="90,70,50,30",
        help=(
            "Comma-separated JPEG quality levels. "
            "Example: 90,70,50,30"
        ),
    )

    parser.add_argument(
        "--skipJpeg",
        action="store_true",
        help="Skip JPEG-compression evaluation.",
    )

    # ------------------------------------------------------------------
    # Blur settings
    # ------------------------------------------------------------------

    parser.add_argument(
        "--blurRadii",
        type=str,
        default="1.5",
        help=(
            "Comma-separated Gaussian-blur radii. "
            "Example: 0.5,1.0,1.5,2.0"
        ),
    )

    parser.add_argument(
        "--skipBlur",
        action="store_true",
        help="Skip Gaussian-blur evaluation.",
    )

    # ------------------------------------------------------------------
    # Gaussian-noise settings
    # ------------------------------------------------------------------

    parser.add_argument(
        "--noiseStds",
        type=str,
        default="0.005,0.01,0.02,0.03,0.05",
        help=(
            "Comma-separated Gaussian-noise standard deviations in "
            "the [0,1] image-tensor range."
        ),
    )

    parser.add_argument(
        "--skipNoise",
        action="store_true",
        help="Skip Gaussian-noise evaluation.",
    )

    # ------------------------------------------------------------------
    # Optional outputs
    # ------------------------------------------------------------------

    parser.add_argument(
        "--savePatchMaps",
        action="store_true",
        help=(
            "Save patch probability, target, and attention maps for "
            "every robustness condition. This can use substantial disk "
            "space."
        ),
    )

    parser.add_argument(
        "--oracleThresholdSteps",
        type=int,
        default=1001,
        help=(
            "Number of thresholds used for the diagnostic oracle "
            "threshold sweep."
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

    if arguments.oracleThresholdSteps < 2:
        raise ValueError(
            "oracleThresholdSteps must be at least 2."
        )


def parseIntegerList(
    text: str,
    minimum: int | None = None,
    maximum: int | None = None,
) -> list[int]:
    values = []

    for component in text.split(","):
        component = component.strip()

        if not component:
            continue

        value = int(
            component
        )

        if (
            minimum is not None
            and value < minimum
        ):
            raise ValueError(
                f"Value {value} is below the minimum {minimum}."
            )

        if (
            maximum is not None
            and value > maximum
        ):
            raise ValueError(
                f"Value {value} exceeds the maximum {maximum}."
            )

        values.append(
            value
        )

    if not values:
        raise ValueError(
            f"No valid integer values found in: {text!r}"
        )

    return list(
        dict.fromkeys(
            values
        )
    )


def parseFloatList(
    text: str,
    minimum: float | None = None,
) -> list[float]:
    values = []

    for component in text.split(","):
        component = component.strip()

        if not component:
            continue

        value = float(
            component
        )

        if (
            minimum is not None
            and value < minimum
        ):
            raise ValueError(
                f"Value {value} is below the minimum {minimum}."
            )

        values.append(
            value
        )

    if not values:
        raise ValueError(
            f"No valid floating-point values found in: {text!r}"
        )

    uniqueValues = []

    for value in values:
        if value not in uniqueValues:
            uniqueValues.append(
                value
            )

    return uniqueValues


def sanitizeName(
    value: str,
) -> str:
    result = re.sub(
        r"[^a-zA-Z0-9._-]+",
        "_",
        str(value).strip(),
    ).strip("_")

    return result or "condition"


def buildRobustnessConditions(
    arguments: argparse.Namespace,
) -> list[dict[str, Any]]:
    """
    Build the complete robustness condition list.

    The clean condition is always evaluated first because all corruption
    drops are calculated relative to it.
    """

    conditions = [
        {
            "conditionName": "Clean",
            "conditionKey": "clean",
            "corruption": "clean",
            "severity": 0.0,
            "jpegQuality": 100,
            "blurRadius": 0.0,
            "noiseStd": 0.0,
        },
    ]

    if not arguments.skipJpeg:
        jpegQualities = parseIntegerList(
            arguments.jpegQualities,
            minimum=1,
            maximum=100,
        )

        for quality in jpegQualities:
            conditions.append({
                "conditionName": (
                    f"JPEG {quality}"
                ),
                "conditionKey": (
                    f"jpeg_q{quality}"
                ),
                "corruption": "jpeg",
                "severity": float(
                    100 - quality
                ),
                "jpegQuality": int(
                    quality
                ),
                "blurRadius": 0.0,
                "noiseStd": 0.0,
            })

    if not arguments.skipBlur:
        blurRadii = parseFloatList(
            arguments.blurRadii,
            minimum=0.0,
        )

        for radius in blurRadii:
            conditions.append({
                "conditionName": (
                    f"Blur radius {radius:g}"
                ),
                "conditionKey": (
                    f"blur_r{radius:g}"
                ),
                "corruption": "blur",
                "severity": float(
                    radius
                ),
                "jpegQuality": 100,
                "blurRadius": float(
                    radius
                ),
                "noiseStd": 0.0,
            })

    if not arguments.skipNoise:
        noiseStds = parseFloatList(
            arguments.noiseStds,
            minimum=0.0,
        )

        for noiseStd in noiseStds:
            conditions.append({
                "conditionName": (
                    f"Gaussian noise {noiseStd:g}"
                ),
                "conditionKey": (
                    f"gaussian_noise_{noiseStd:g}"
                ),
                "corruption": "gaussian_noise",
                "severity": float(
                    noiseStd
                ),
                "jpegQuality": 100,
                "blurRadius": 0.0,
                "noiseStd": float(
                    noiseStd
                ),
            })

    return conditions


def prepareOutputDirectory(
    arguments: argparse.Namespace,
    checkpointPath: Path,
) -> Path:
    if arguments.outputDirectory is not None:
        outputDirectory = (
            Path(
                arguments.outputDirectory
            )
            .expanduser()
            .resolve()
        )

    else:
        outputDirectory = (
            checkpointPath.parent
            / f"{arguments.split}_robustness"
        )

    outputDirectory.mkdir(
        parents=True,
        exist_ok=True,
    )

    return outputDirectory


def calculateOracleThresholdDiagnostic(
    predictionRecords: list[dict[str, Any]],
    thresholdSteps: int,
) -> dict[str, float]:
    """
    Diagnose threshold/calibration shift.

    The threshold is optimized directly on the evaluated split, so this
    is an oracle diagnostic and must not be reported as valid deployed
    performance.

    A valid recalibrated threshold must be selected on a separate
    validation set.
    """

    if not predictionRecords:
        raise ValueError(
            "No prediction records were provided."
        )

    trueLabels = np.asarray(
        [
            int(
                record["trueLabel"]
            )
            for record in predictionRecords
        ],
        dtype=np.int64,
    )

    fakeProbabilities = np.asarray(
        [
            float(
                record["fakeProbability"]
            )
            for record in predictionRecords
        ],
        dtype=np.float64,
    )

    fixedPredictions = (
        fakeProbabilities >= 0.5
    ).astype(
        np.int64
    )

    fixedBalancedAccuracy = (
        balanced_accuracy_score(
            trueLabels,
            fixedPredictions,
        )
    )

    thresholds = np.linspace(
        0.0,
        1.0,
        thresholdSteps,
    )

    thresholdScores = np.empty(
        thresholdSteps,
        dtype=np.float64,
    )

    for index, threshold in enumerate(
        thresholds
    ):
        predictions = (
            fakeProbabilities
            >= threshold
        ).astype(
            np.int64
        )

        thresholdScores[
            index
        ] = balanced_accuracy_score(
            trueLabels,
            predictions,
        )

    bestIndex = int(
        np.argmax(
            thresholdScores
        )
    )

    bestThreshold = float(
        thresholds[
            bestIndex
        ]
    )

    bestBalancedAccuracy = float(
        thresholdScores[
            bestIndex
        ]
    )

    return {
        "fixedThreshold": 0.5,

        "fixedThresholdBalancedAccuracy": float(
            fixedBalancedAccuracy
        ),

        "oracleBestThreshold": (
            bestThreshold
        ),

        "oracleBestBalancedAccuracy": (
            bestBalancedAccuracy
        ),

        "oracleImprovement": float(
            bestBalancedAccuracy
            - fixedBalancedAccuracy
        ),

        "meanFakeProbability": float(
            fakeProbabilities.mean()
        ),

        "predictedFakeRateAtHalf": float(
            fixedPredictions.mean()
        ),
    }


def addConditionInformation(
    predictionRecords: list[dict[str, Any]],
    condition: dict[str, Any],
) -> list[dict[str, Any]]:
    updatedRecords = []

    for record in predictionRecords:
        updatedRecord = dict(
            record
        )

        updatedRecord.update({
            "robustnessCondition": (
                condition[
                    "conditionName"
                ]
            ),

            "conditionKey": (
                condition[
                    "conditionKey"
                ]
            ),

            "corruptionType": (
                condition[
                    "corruption"
                ]
            ),

            "severity": (
                condition[
                    "severity"
                ]
            ),

            "jpegQuality": (
                condition[
                    "jpegQuality"
                ]
            ),

            "blurRadius": (
                condition[
                    "blurRadius"
                ]
            ),

            "noiseStd": (
                condition[
                    "noiseStd"
                ]
            ),
        })

        updatedRecords.append(
            updatedRecord
        )

    return updatedRecords


def evaluateCondition(
    condition: dict[str, Any],
    model,
    lossFunction,
    samples: list[dict],
    device: torch.device,
    batchSize: int,
    workers: int,
    seed: int,
    useAmp: bool,
    savePatchMaps: bool,
    outputDirectory: Path,
    oracleThresholdSteps: int,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
]:
    """
    Evaluate one corruption condition.
    """

    print("\n" + "=" * 100)

    print(
        f"CONDITION: "
        f"{condition['conditionName']}"
    )

    print("=" * 100)

    transform = buildEvaluationTransform(
        inputSize=model.inputSize,

        corruption=condition[
            "corruption"
        ],

        jpegQuality=condition[
            "jpegQuality"
        ],

        blurRadius=condition[
            "blurRadius"
        ],

        noiseStd=condition[
            "noiseStd"
        ],
    )

    _, loader = buildSingleSplitLoader(
        samples=samples,

        transform=transform,

        patchGridSize=model.patchGridSize,

        batchSize=batchSize,

        workers=workers,

        seed=seed,
    )

    validateLoaderBatch(
        loader=loader,
        expectedPatchCount=model.patchCount,
    )

    result = evaluateOneEpoch(
        model=model,

        loader=loader,

        lossFunction=lossFunction,

        device=device,

        useAmp=useAmp,

        collectPredictions=True,

        collectPatchMaps=savePatchMaps,
    )

    metrics = dict(
        result[
            "metrics"
        ]
    )

    predictionRecords = addConditionInformation(
        predictionRecords=result[
            "predictions"
        ],

        condition=condition,
    )

    thresholdDiagnostic = (
        calculateOracleThresholdDiagnostic(
            predictionRecords=predictionRecords,

            thresholdSteps=(
                oracleThresholdSteps
            ),
        )
    )

    metrics.update({
        "conditionName": (
            condition[
                "conditionName"
            ]
        ),

        "conditionKey": (
            condition[
                "conditionKey"
            ]
        ),

        "corruptionType": (
            condition[
                "corruption"
            ]
        ),

        "severity": (
            condition[
                "severity"
            ]
        ),

        "jpegQuality": (
            condition[
                "jpegQuality"
            ]
        ),

        "blurRadius": (
            condition[
                "blurRadius"
            ]
        ),

        "noiseStd": (
            condition[
                "noiseStd"
            ]
        ),

        **thresholdDiagnostic,
    })

    if savePatchMaps:
        patchMapPath = (
            outputDirectory
            / (
                "patchMaps_"
                f"{sanitizeName(condition['conditionKey'])}"
                ".pt"
            )
        )

        torch.save(
            result[
                "patchMaps"
            ],
            patchMapPath,
        )

        metrics[
            "patchMapsPath"
        ] = str(
            patchMapPath
        )

    printConditionSummary(
        metrics
    )

    return (
        metrics,
        predictionRecords,
    )


def printOptionalMetric(
    metrics: dict[str, Any],
    metricName: str,
) -> str:
    value = metrics.get(
        metricName
    )

    if value is None:
        return "n/a"

    return f"{float(value):.4f}"


def printConditionSummary(
    metrics: dict[str, Any],
) -> None:
    print(
        f"Accuracy                  : "
        f"{printOptionalMetric(metrics, 'accuracy')}"
    )

    print(
        f"Balanced accuracy         : "
        f"{printOptionalMetric(metrics, 'balancedAccuracy')}"
    )

    print(
        f"Fake recall               : "
        f"{printOptionalMetric(metrics, 'fakeRecall')}"
    )

    print(
        f"Real recall               : "
        f"{printOptionalMetric(metrics, 'realRecall')}"
    )

    print(
        f"AUROC                     : "
        f"{printOptionalMetric(metrics, 'auroc')}"
    )

    print(
        f"Patch average precision   : "
        f"{printOptionalMetric(metrics, 'fakeOnly_patchAveragePrecision')}"
    )

    print(
        f"Attention inside mask     : "
        f"{printOptionalMetric(metrics, 'meanAttentionMassInsideMask')}"
    )

    print(
        f"Predicted fake rate       : "
        f"{printOptionalMetric(metrics, 'predictedFakeRate')}"
    )

    print(
        f"Oracle threshold          : "
        f"{printOptionalMetric(metrics, 'oracleBestThreshold')}"
    )

    print(
        f"Oracle balanced accuracy  : "
        f"{printOptionalMetric(metrics, 'oracleBestBalancedAccuracy')}"
    )


def addDropsFromClean(
    metricsRows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    cleanRows = [
        row
        for row in metricsRows
        if row[
            "conditionKey"
        ]
        == "clean"
    ]

    if len(cleanRows) != 1:
        raise RuntimeError(
            "Exactly one clean robustness row is required."
        )

    cleanMetrics = cleanRows[
        0
    ]

    metricsForDrop = [
        "accuracy",
        "balancedAccuracy",
        "fakeRecall",
        "realRecall",
        "f1",
        "auroc",
        "averagePrecision",
        "fakeOnly_patchAveragePrecision",
        "fakeOnly_patchIoU",
        "meanAttentionMassInsideMask",
    ]

    updatedRows = []

    for row in metricsRows:
        updatedRow = dict(
            row
        )

        for metricName in metricsForDrop:
            cleanValue = cleanMetrics.get(
                metricName
            )

            currentValue = row.get(
                metricName
            )

            dropColumn = (
                f"{metricName}DropFromClean"
            )

            if (
                cleanValue is None
                or currentValue is None
            ):
                updatedRow[
                    dropColumn
                ] = None

            else:
                # Positive values mean performance became worse.
                updatedRow[
                    dropColumn
                ] = float(
                    cleanValue
                    - currentValue
                )

        updatedRows.append(
            updatedRow
        )

    return updatedRows


def reorderSummaryColumns(
    summary: pd.DataFrame,
) -> pd.DataFrame:
    preferredColumns = [
        "conditionName",
        "conditionKey",
        "corruptionType",
        "severity",
        "jpegQuality",
        "blurRadius",
        "noiseStd",

        "sampleCount",

        "accuracy",
        "balancedAccuracy",
        "precision",
        "fakeRecall",
        "realRecall",
        "f1",
        "auroc",
        "averagePrecision",

        "truePositive",
        "trueNegative",
        "falsePositive",
        "falseNegative",

        "predictedFakeRate",
        "meanRealScore",
        "meanFakeScore",

        "fakeOnly_patchPrecision",
        "fakeOnly_patchRecall",
        "fakeOnly_patchF1",
        "fakeOnly_patchIoU",
        "fakeOnly_patchAuroc",
        "fakeOnly_patchAveragePrecision",

        "meanAttentionMassInsideMask",
        "medianAttentionMassInsideMask",

        "meanMaximumPatchProbability",
        "meanTopKPatchProbability",

        "fixedThreshold",
        "fixedThresholdBalancedAccuracy",
        "oracleBestThreshold",
        "oracleBestBalancedAccuracy",
        "oracleImprovement",
        "predictedFakeRateAtHalf",

        "accuracyDropFromClean",
        "balancedAccuracyDropFromClean",
        "fakeRecallDropFromClean",
        "realRecallDropFromClean",
        "f1DropFromClean",
        "aurocDropFromClean",
        "averagePrecisionDropFromClean",
        "fakeOnly_patchAveragePrecisionDropFromClean",
        "fakeOnly_patchIoUDropFromClean",
        "meanAttentionMassInsideMaskDropFromClean",
    ]

    existingPreferred = [
        column
        for column in preferredColumns
        if column in summary.columns
    ]

    remainingColumns = [
        column
        for column in summary.columns
        if column not in existingPreferred
    ]

    return summary[
        existingPreferred
        + remainingColumns
    ]


def reorderPredictionColumns(
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    preferredColumns = [
        "robustnessCondition",
        "conditionKey",
        "corruptionType",
        "severity",
        "jpegQuality",
        "blurRadius",
        "noiseStd",

        "datasetIndex",
        "imagePath",
        "maskPath",
        "originalId",
        "maskType",
        "variationId",
        "cropSize",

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

    existingPreferred = [
        column
        for column in preferredColumns
        if column in predictions.columns
    ]

    remainingColumns = [
        column
        for column in predictions.columns
        if column not in existingPreferred
    ]

    return predictions[
        existingPreferred
        + remainingColumns
    ]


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

    conditions = buildRobustnessConditions(
        arguments
    )

    print("\n" + "=" * 100)
    print("PATCH-AWARE ROBUSTNESS EVALUATION")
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
        f"Condition count           : "
        f"{len(conditions)}"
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

    evaluationSamples = samplesBySplit[
        arguments.split
    ]

    allMetrics = []

    allPredictions = []

    for condition in conditions:
        (
            conditionMetrics,
            conditionPredictions,
        ) = evaluateCondition(
            condition=condition,

            model=model,

            lossFunction=lossFunction,

            samples=evaluationSamples,

            device=device,

            batchSize=arguments.batchSize,

            workers=arguments.workers,

            seed=seed,

            useAmp=useAmp,

            savePatchMaps=(
                arguments.savePatchMaps
            ),

            outputDirectory=outputDirectory,

            oracleThresholdSteps=(
                arguments.oracleThresholdSteps
            ),
        )

        allMetrics.append(
            conditionMetrics
        )

        allPredictions.extend(
            conditionPredictions
        )

    allMetrics = addDropsFromClean(
        allMetrics
    )

    summary = pd.DataFrame(
        allMetrics
    )

    summary = reorderSummaryColumns(
        summary
    )

    predictions = pd.DataFrame(
        allPredictions
    )

    predictions = reorderPredictionColumns(
        predictions
    )

    summaryPath = (
        outputDirectory
        / "robustnessSummary.csv"
    )

    predictionsPath = (
        outputDirectory
        / "robustnessPredictions.csv"
    )

    metricsPath = (
        outputDirectory
        / "robustnessMetrics.json"
    )

    configPath = (
        outputDirectory
        / "robustnessConfig.json"
    )

    summary.to_csv(
        summaryPath,
        index=False,
    )

    predictions.to_csv(
        predictionsPath,
        index=False,
    )

    metricsByCondition = {
        row["conditionKey"]: row
        for row in allMetrics
    }

    saveJson(
        metricsByCondition,
        metricsPath,
    )

    robustnessConfiguration = {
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

        "conditionCount": len(
            conditions
        ),

        "conditions": conditions,

        "oracleThresholdSteps": (
            arguments.oracleThresholdSteps
        ),

        "oracleThresholdWarning": (
            "Oracle thresholds were selected on the evaluated split "
            "and are diagnostic only. A valid threshold must be selected "
            "on a separate validation split."
        ),

        "savePatchMaps": (
            arguments.savePatchMaps
        ),

        "sampleCounts": makeJsonSafe(
            countsBySplit
        ),

        "datasetInfo": makeJsonSafe(
            datasetInfo
        ),

        "modelConfig": checkpoint[
            "modelConfig"
        ],

        "lossConfig": checkpoint[
            "lossConfig"
        ],
    }

    saveJson(
        robustnessConfiguration,
        configPath,
    )

    print("\n" + "=" * 100)
    print("ROBUSTNESS EVALUATION COMPLETE")
    print("=" * 100)

    print(
        f"Summary                   : "
        f"{summaryPath}"
    )

    print(
        f"Predictions               : "
        f"{predictionsPath}"
    )

    print(
        f"Metrics JSON              : "
        f"{metricsPath}"
    )

    print(
        f"Configuration             : "
        f"{configPath}"
    )

    if arguments.savePatchMaps:
        print(
            "Patch maps                : "
            "one .pt file per condition"
        )

    print("=" * 100)

    displayColumns = [
        column
        for column in [
            "conditionName",
            "accuracy",
            "balancedAccuracy",
            "fakeRecall",
            "realRecall",
            "auroc",
            "fakeOnly_patchAveragePrecision",
            "meanAttentionMassInsideMask",
            "oracleBestThreshold",
            "oracleBestBalancedAccuracy",
            "aurocDropFromClean",
        ]
        if column in summary.columns
    ]

    print(
        summary[
            displayColumns
        ].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()