from pathlib import Path
import argparse
import csv
import math
import statistics
import warnings

import torch

from src.baseline.metrics import calculateMetrics

from src.util import (
    readCheckpoint,
    saveJson,
)


# ---------------------------------------------------------------------------
# Stage 6 configuration
# ---------------------------------------------------------------------------

LOWER_QUANTILE = 0.33
UPPER_QUANTILE = 0.67

DIFFICULTY_NAMES = (
    "hard",
    "medium",
    "easy",
)


# ---------------------------------------------------------------------------
# Command-line arguments
# ---------------------------------------------------------------------------

def parseArguments():
    """
    Parse command-line arguments for Stage 6 difficulty evaluation.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Stage 6: Evaluate fake-image detection performance "
            "for hard, medium, and easy manipulation-size groups."
        )
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help=(
            "Path to the bestModel.pth checkpoint belonging to "
            "the experiment being analysed."
        ),
    )

    return parser.parse_args()


def validateArguments(args):
    """
    Validate Stage 6 command-line arguments.
    """

    checkpointPath = Path(
        args.checkpoint
    )

    if not checkpointPath.exists():
        raise FileNotFoundError(
            f"Checkpoint does not exist: {checkpointPath}"
        )


# ---------------------------------------------------------------------------
# CSV reading
# ---------------------------------------------------------------------------

def readCsvRecords(
    inputPath,
    requiredFields,
):
    """
    Read a CSV file and validate that required columns exist.

    Returns:
        records
        fieldNames
    """

    inputPath = Path(
        inputPath
    )

    if not inputPath.exists():
        raise FileNotFoundError(
            f"Required Stage 6 input does not exist: {inputPath}"
        )

    with inputPath.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as csvFile:
        reader = csv.DictReader(
            csvFile
        )

        fieldNames = (
            reader.fieldnames
            if reader.fieldnames is not None
            else []
        )

        records = list(
            reader
        )

    if not records:
        raise ValueError(
            f"CSV file contains no data rows: {inputPath}"
        )

    missingFields = [
        field
        for field in requiredFields
        if field not in fieldNames
    ]

    if missingFields:
        raise ValueError(
            f"CSV file is missing required fields: {inputPath}\n"
            + ", ".join(missingFields)
        )

    return records, fieldNames


# ---------------------------------------------------------------------------
# Numeric parsing helpers
# ---------------------------------------------------------------------------

def parseFloatValue(
    value,
    fieldName,
    rowIndex,
):
    """
    Parse one required numeric field as float.
    """

    valueText = str(
        value
    ).strip()

    if not valueText:
        raise ValueError(
            f"Row {rowIndex} has an empty required "
            f"numeric field '{fieldName}'."
        )

    try:
        numericValue = float(
            valueText
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Row {rowIndex} has invalid "
            f"{fieldName}={value!r}."
        ) from error

    return numericValue


def parseBinaryLabel(
    value,
    fieldName,
    rowIndex,
):
    """
    Parse and validate a binary classification label.
    """

    try:
        label = int(
            value
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Row {rowIndex} has invalid "
            f"{fieldName}={value!r}."
        ) from error

    if label not in (0, 1):
        raise ValueError(
            f"Row {rowIndex} has non-binary "
            f"{fieldName}={label}."
        )

    return label


# ---------------------------------------------------------------------------
# Quantile calculation
# ---------------------------------------------------------------------------

def calculateQuantile(
    values,
    quantile,
):
    """
    Calculate one quantile using linear interpolation.

    For sorted values x and position:

        position = (n - 1) * quantile

    values around the position are linearly interpolated.

    This avoids depending on NumPy solely for percentile calculation.
    """

    if not values:
        raise ValueError(
            "Cannot calculate a quantile from an empty value list."
        )

    if not 0.0 <= quantile <= 1.0:
        raise ValueError(
            "quantile must lie between 0 and 1."
        )

    sortedValues = sorted(
        float(value)
        for value in values
    )

    if len(sortedValues) == 1:
        return sortedValues[0]

    position = (
        len(sortedValues) - 1
    ) * quantile

    lowerIndex = math.floor(
        position
    )

    upperIndex = math.ceil(
        position
    )

    if lowerIndex == upperIndex:
        return sortedValues[
            lowerIndex
        ]

    interpolationWeight = (
        position - lowerIndex
    )

    lowerValue = sortedValues[
        lowerIndex
    ]

    upperValue = sortedValues[
        upperIndex
    ]

    return (
        lowerValue
        + interpolationWeight
        * (
            upperValue
            - lowerValue
        )
    )


# ---------------------------------------------------------------------------
# Difficulty assignment
# ---------------------------------------------------------------------------

def assignDifficulty(
    maskRatio,
    q33,
    q67,
):
    """
    Assign one fake image to a difficulty group.

    Rules:

        hard:
            maskRatio <= Q33

        medium:
            Q33 < maskRatio <= Q67

        easy:
            maskRatio > Q67
    """

    if maskRatio <= q33:
        return "hard"

    if maskRatio <= q67:
        return "medium"

    return "easy"


# ---------------------------------------------------------------------------
# Build thresholds from TRAINING fake masks only
# ---------------------------------------------------------------------------

def calculateDifficultyThresholds(
    maskRatioRecords,
):
    """
    Calculate Q33 and Q67 exclusively from training fake-image mask ratios.

    maskRatios.csv contains only fake images, so filtering is performed
    using the split column.
    """

    trainingRatios = []

    for rowIndex, record in enumerate(
        maskRatioRecords
    ):
        splitName = str(
            record["split"]
        ).strip().lower()

        if splitName != "training":
            continue

        maskRatio = parseFloatValue(
            value=record["maskRatio"],
            fieldName="maskRatio",
            rowIndex=rowIndex,
        )

        if not 0.0 <= maskRatio <= 1.0:
            raise ValueError(
                f"Training mask ratio outside [0, 1] "
                f"at row {rowIndex}: {maskRatio}"
            )

        trainingRatios.append(
            maskRatio
        )

    if not trainingRatios:
        raise ValueError(
            "No training fake mask ratios were found in maskRatios.csv."
        )

    q33 = calculateQuantile(
        values=trainingRatios,
        quantile=LOWER_QUANTILE,
    )

    q67 = calculateQuantile(
        values=trainingRatios,
        quantile=UPPER_QUANTILE,
    )

    if q33 >= q67:
        raise ValueError(
            "Training mask-ratio distribution does not support meaningful "
            "three-way difficulty grouping because the thresholds collapsed:\n"
            f"  Q33={q33}\n"
            f"  Q67={q67}\n"
            "A different grouping strategy would be required."
        )

    trainingGroupCounts = {
        difficulty: 0
        for difficulty in DIFFICULTY_NAMES
    }

    for maskRatio in trainingRatios:
        difficulty = assignDifficulty(
            maskRatio=maskRatio,
            q33=q33,
            q67=q67,
        )

        trainingGroupCounts[
            difficulty
        ] += 1

    emptyTrainingGroups = [
        difficulty
        for difficulty, count in trainingGroupCounts.items()
        if count == 0
    ]

    if emptyTrainingGroups:
        raise ValueError(
            "One or more training difficulty groups are empty: "
            + ", ".join(
                emptyTrainingGroups
            )
        )

    return {
        "q33": q33,
        "q67": q67,
        "trainingFakeCount": len(
            trainingRatios
        ),
        "trainingGroupCounts": trainingGroupCounts,
    }


# ---------------------------------------------------------------------------
# Validate Stage 5 prediction data
# ---------------------------------------------------------------------------

def validatePredictionRecords(
    predictionRecords,
):
    """
    Validate Stage 5 predictionsWithMaskRatio.csv records.

    Fake images must have:
        valid maskRatio

    Real images may have:
        empty maskRatio
    """

    fakeCount = 0
    realCount = 0

    for rowIndex, record in enumerate(
        predictionRecords
    ):
        trueLabel = parseBinaryLabel(
            value=record["trueLabel"],
            fieldName="trueLabel",
            rowIndex=rowIndex,
        )

        parseBinaryLabel(
            value=record["predictedLabel"],
            fieldName="predictedLabel",
            rowIndex=rowIndex,
        )

        fakeProbability = parseFloatValue(
            value=record["fakeProbability"],
            fieldName="fakeProbability",
            rowIndex=rowIndex,
        )

        if not 0.0 <= fakeProbability <= 1.0:
            raise ValueError(
                f"fakeProbability outside [0, 1] "
                f"at row {rowIndex}: {fakeProbability}"
            )

        if trueLabel == 0:
            realCount += 1
            continue

        fakeCount += 1

        maskRatio = parseFloatValue(
            value=record["maskRatio"],
            fieldName="maskRatio",
            rowIndex=rowIndex,
        )

        if not 0.0 <= maskRatio <= 1.0:
            raise ValueError(
                f"Fake-image maskRatio outside [0, 1] "
                f"at row {rowIndex}: {maskRatio}"
            )

    if fakeCount == 0:
        raise ValueError(
            "No fake test predictions were found."
        )

    if realCount == 0:
        raise ValueError(
            "No real test predictions were found."
        )

    return {
        "realCount": realCount,
        "fakeCount": fakeCount,
        "totalCount": (
            realCount
            + fakeCount
        ),
    }


# ---------------------------------------------------------------------------
# Add difficulty labels to test predictions
# ---------------------------------------------------------------------------

def addDifficultyLabels(
    predictionRecords,
    q33,
    q67,
):
    """
    Add a difficulty field to every prediction record.

    Fake images:
        hard / medium / easy

    Real images:
        difficulty = ""
    """

    enrichedRecords = []

    for rowIndex, record in enumerate(
        predictionRecords
    ):
        enrichedRecord = dict(
            record
        )

        trueLabel = parseBinaryLabel(
            value=record["trueLabel"],
            fieldName="trueLabel",
            rowIndex=rowIndex,
        )

        if trueLabel == 0:
            enrichedRecord[
                "difficulty"
            ] = ""

        else:
            maskRatio = parseFloatValue(
                value=record["maskRatio"],
                fieldName="maskRatio",
                rowIndex=rowIndex,
            )

            enrichedRecord[
                "difficulty"
            ] = assignDifficulty(
                maskRatio=maskRatio,
                q33=q33,
                q67=q67,
            )

        enrichedRecords.append(
            enrichedRecord
        )

    return enrichedRecords


# ---------------------------------------------------------------------------
# Fake-only difficulty metrics
# ---------------------------------------------------------------------------

def calculateFakeOnlyDifficultyMetrics(
    predictionRecords,
):
    """
    Calculate performance separately for hard, medium, and easy fake images.

    Primary metric:
        fake recall = TP / (TP + FN)

    Also reports:
        sample count
        true positives
        false negatives
        mean fake probability
        minimum mask ratio
        maximum mask ratio
        mean mask ratio
        median mask ratio
    """

    groups = {
        difficulty: []
        for difficulty in DIFFICULTY_NAMES
    }

    for record in predictionRecords:
        trueLabel = int(
            record["trueLabel"]
        )

        if trueLabel != 1:
            continue

        difficulty = record[
            "difficulty"
        ]

        if difficulty not in groups:
            raise ValueError(
                "Unexpected difficulty label: "
                f"{difficulty!r}"
            )

        groups[
            difficulty
        ].append(
            record
        )

    metricsByDifficulty = {}

    for difficulty in DIFFICULTY_NAMES:
        groupRecords = groups[
            difficulty
        ]

        if not groupRecords:
            warnings.warn(
                f"No fake test images were assigned to "
                f"difficulty='{difficulty}'.",
                RuntimeWarning,
            )

            metricsByDifficulty[
                difficulty
            ] = {
                "count": 0,
                "truePositive": 0,
                "falseNegative": 0,
                "fakeRecall": None,
                "meanFakeProbability": None,
                "minimumMaskRatio": None,
                "maximumMaskRatio": None,
                "meanMaskRatio": None,
                "medianMaskRatio": None,
            }

            continue

        predictions = [
            int(
                record["predictedLabel"]
            )
            for record in groupRecords
        ]

        fakeProbabilities = [
            float(
                record["fakeProbability"]
            )
            for record in groupRecords
        ]

        maskRatios = [
            float(
                record["maskRatio"]
            )
            for record in groupRecords
        ]

        truePositive = sum(
            prediction == 1
            for prediction in predictions
        )

        falseNegative = sum(
            prediction == 0
            for prediction in predictions
        )

        fakeRecall = (
            truePositive
            / len(groupRecords)
        )

        metricsByDifficulty[
            difficulty
        ] = {
            "count": len(
                groupRecords
            ),

            "truePositive": truePositive,

            "falseNegative": falseNegative,

            "fakeRecall": fakeRecall,

            "meanFakeProbability": statistics.mean(
                fakeProbabilities
            ),

            "minimumMaskRatio": min(
                maskRatios
            ),

            "maximumMaskRatio": max(
                maskRatios
            ),

            "meanMaskRatio": statistics.mean(
                maskRatios
            ),

            "medianMaskRatio": statistics.median(
                maskRatios
            ),
        }

    return metricsByDifficulty


# ---------------------------------------------------------------------------
# Controlled binary analysis
# ---------------------------------------------------------------------------

def calculateControlledBinaryMetrics(
    predictionRecords,
):
    """
    Calculate full binary classification metrics for each difficulty group.

    For every difficulty level, use:

        the same complete real test set
        +
        only fake test images belonging to that difficulty group

    This allows calculation of:
        accuracy
        balanced accuracy
        precision
        recall
        F1
        AUROC

    while keeping the real-image comparison set constant.
    """

    realRecords = [
        record
        for record in predictionRecords
        if int(record["trueLabel"]) == 0
    ]

    if not realRecords:
        raise ValueError(
            "Controlled binary analysis requires real test images."
        )

    metricsByDifficulty = {}

    for difficulty in DIFFICULTY_NAMES:
        fakeRecords = [
            record
            for record in predictionRecords
            if (
                int(record["trueLabel"]) == 1
                and record["difficulty"] == difficulty
            )
        ]

        if not fakeRecords:
            metricsByDifficulty[
                difficulty
            ] = None

            continue

        combinedRecords = (
            realRecords
            + fakeRecords
        )

        labels = [
            int(
                record["trueLabel"]
            )
            for record in combinedRecords
        ]

        predictions = [
            int(
                record["predictedLabel"]
            )
            for record in combinedRecords
        ]

        scores = [
            float(
                record["fakeProbability"]
            )
            for record in combinedRecords
        ]

        metrics = calculateMetrics(
            labels=labels,
            preds=predictions,
            scores=scores,
        )

        metrics[
            "realSampleCount"
        ] = len(
            realRecords
        )

        metrics[
            "fakeSampleCount"
        ] = len(
            fakeRecords
        )

        metrics[
            "totalControlledSampleCount"
        ] = len(
            combinedRecords
        )

        metricsByDifficulty[
            difficulty
        ] = metrics

    return metricsByDifficulty


# ---------------------------------------------------------------------------
# Save predictions with difficulty labels
# ---------------------------------------------------------------------------

def savePredictionsWithDifficultyCsv(
    records,
    originalFieldNames,
    outputPath,
):
    """
    Save test predictions enriched with difficulty labels.
    """

    outputPath = Path(
        outputPath
    )

    outputPath.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldNames = list(
        originalFieldNames
    )

    if "difficulty" not in fieldNames:
        fieldNames.append(
            "difficulty"
        )

    with outputPath.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csvFile:
        writer = csv.DictWriter(
            csvFile,
            fieldnames=fieldNames,
            extrasaction="ignore",
        )

        writer.writeheader()

        for record in records:
            writer.writerow(
                {
                    field: record.get(
                        field,
                        "",
                    )
                    for field in fieldNames
                }
            )

    return outputPath


# ---------------------------------------------------------------------------
# Terminal summary
# ---------------------------------------------------------------------------

def printDifficultySummary(
    thresholds,
    fakeOnlyMetrics,
    controlledMetrics,
):
    """
    Print Stage 6 thresholds and performance summary.
    """

    print("\n" + "=" * 88)
    print("STAGE 6 — EASY / MEDIUM / HARD DIFFICULTY EVALUATION")
    print("=" * 88)

    print(
        f"Lower training quantile   : "
        f"Q33 = {thresholds['q33']:.6f}"
    )

    print(
        f"Upper training quantile   : "
        f"Q67 = {thresholds['q67']:.6f}"
    )

    print(
        f"Training fake samples     : "
        f"{thresholds['trainingFakeCount']}"
    )

    print("\nTraining difficulty-group counts:")

    for difficulty in DIFFICULTY_NAMES:
        print(
            f"  {difficulty:<10}: "
            f"{thresholds['trainingGroupCounts'][difficulty]}"
        )

    print("\nDifficulty rules:")

    print(
        f"  hard      : maskRatio <= "
        f"{thresholds['q33']:.6f}"
    )

    print(
        f"  medium    : "
        f"{thresholds['q33']:.6f} < maskRatio <= "
        f"{thresholds['q67']:.6f}"
    )

    print(
        f"  easy      : maskRatio > "
        f"{thresholds['q67']:.6f}"
    )

    print("\n" + "-" * 88)
    print("FAKE-ONLY TEST PERFORMANCE")
    print("-" * 88)

    for difficulty in DIFFICULTY_NAMES:
        metrics = fakeOnlyMetrics[
            difficulty
        ]

        print(
            f"\n{difficulty.upper()}"
        )

        print(
            f"  Fake images             : "
            f"{metrics['count']}"
        )

        if metrics["count"] == 0:
            continue

        print(
            f"  True positives          : "
            f"{metrics['truePositive']}"
        )

        print(
            f"  False negatives         : "
            f"{metrics['falseNegative']}"
        )

        print(
            f"  Fake recall             : "
            f"{metrics['fakeRecall']:.4f}"
        )

        print(
            f"  Mean fake probability   : "
            f"{metrics['meanFakeProbability']:.4f}"
        )

        print(
            f"  Mean mask ratio         : "
            f"{metrics['meanMaskRatio']:.6f}"
        )

        print(
            f"  Median mask ratio       : "
            f"{metrics['medianMaskRatio']:.6f}"
        )

        print(
            f"  Minimum mask ratio      : "
            f"{metrics['minimumMaskRatio']:.6f}"
        )

        print(
            f"  Maximum mask ratio      : "
            f"{metrics['maximumMaskRatio']:.6f}"
        )

    print("\n" + "-" * 88)
    print("CONTROLLED BINARY TEST PERFORMANCE")
    print("-" * 88)

    print(
        "Each group uses the same complete real test set plus "
        "only the fake images from that difficulty group."
    )

    for difficulty in DIFFICULTY_NAMES:
        metrics = controlledMetrics[
            difficulty
        ]

        print(
            f"\n{difficulty.upper()}"
        )

        if metrics is None:
            print(
                "  No fake samples available."
            )
            continue

        print(
            f"  Real images             : "
            f"{metrics['realSampleCount']}"
        )

        print(
            f"  Fake images             : "
            f"{metrics['fakeSampleCount']}"
        )

        print(
            f"  Accuracy                : "
            f"{metrics['accuracy']:.4f}"
        )

        print(
            f"  Balanced accuracy       : "
            f"{metrics['balancedAccuracy']:.4f}"
        )

        print(
            f"  Precision               : "
            f"{metrics['precision']:.4f}"
        )

        print(
            f"  Fake recall             : "
            f"{metrics['recall']:.4f}"
        )

        print(
            f"  F1                      : "
            f"{metrics['f1']:.4f}"
        )

        print(
            f"  AUROC                   : "
            f"{metrics['auroc']:.4f}"
        )

    print("=" * 88)


# ---------------------------------------------------------------------------
# Main Stage 6 entry point
# ---------------------------------------------------------------------------

def main():
    args = parseArguments()

    validateArguments(
        args
    )

    checkpointPath = Path(
        args.checkpoint
    ).resolve()

    experimentPath = (
        checkpointPath.parent
    )

    # --------------------------------------------------------------
    # Read checkpoint only for experiment metadata and traceability.
    # No model inference occurs in Stage 6.
    # --------------------------------------------------------------

    checkpoint = readCheckpoint(
        checkpointPath=checkpointPath,
        device=torch.device("cpu"),
    )

    checkpointMetadata = checkpoint.get(
        "metadata",
        {},
    )

    fakeFolder = checkpointMetadata.get(
        "resolvedFakeFolder",
        None,
    )

    seed = checkpointMetadata.get(
        "seed",
        None,
    )

    balanced = checkpointMetadata.get(
        "balanced",
        None,
    )

    # --------------------------------------------------------------
    # Stage 5 input files.
    # --------------------------------------------------------------

    maskRatiosPath = (
        experimentPath
        / "maskRatios.csv"
    )

    predictionsWithMaskRatioPath = (
        experimentPath
        / "predictionsWithMaskRatio.csv"
    )

    # --------------------------------------------------------------
    # Stage 6 output files.
    # --------------------------------------------------------------

    thresholdsPath = (
        experimentPath
        / "difficultyThresholds.json"
    )

    metricsPath = (
        experimentPath
        / "difficultyMetrics.json"
    )

    predictionsWithDifficultyPath = (
        experimentPath
        / "predictionsWithDifficulty.csv"
    )

    print("\n" + "=" * 88)
    print("STAGE 6 — DIFFICULTY EVALUATION")
    print("=" * 88)

    print(
        f"Checkpoint                : "
        f"{checkpointPath}"
    )

    print(
        f"Experiment directory      : "
        f"{experimentPath}"
    )

    print(
        f"Fake dataset              : "
        f"{fakeFolder}"
    )

    print(
        f"Sampling seed             : "
        f"{seed}"
    )

    print(
        f"Balanced dataset          : "
        f"{balanced}"
    )

    print("=" * 88)

    # --------------------------------------------------------------
    # Read maskRatios.csv from Stage 5.
    # --------------------------------------------------------------

    (
        maskRatioRecords,
        _,
    ) = readCsvRecords(
        inputPath=maskRatiosPath,
        requiredFields=[
            "imagePath",
            "split",
            "maskRatio",
        ],
    )

    # --------------------------------------------------------------
    # Calculate thresholds exclusively from training fake masks.
    # --------------------------------------------------------------

    thresholds = (
        calculateDifficultyThresholds(
            maskRatioRecords=maskRatioRecords,
        )
    )

    # --------------------------------------------------------------
    # Read Stage 5 predictions enriched with mask ratios.
    # --------------------------------------------------------------

    (
        predictionRecords,
        predictionFieldNames,
    ) = readCsvRecords(
        inputPath=predictionsWithMaskRatioPath,
        requiredFields=[
            "imagePath",
            "trueLabel",
            "predictedLabel",
            "fakeProbability",
            "maskRatio",
        ],
    )

    predictionCounts = (
        validatePredictionRecords(
            predictionRecords
        )
    )

    # --------------------------------------------------------------
    # Add hard / medium / easy labels to fake test images.
    # --------------------------------------------------------------

    predictionsWithDifficulty = (
        addDifficultyLabels(
            predictionRecords=predictionRecords,
            q33=thresholds["q33"],
            q67=thresholds["q67"],
        )
    )

    # --------------------------------------------------------------
    # Calculate primary fake-only metrics.
    # --------------------------------------------------------------

    fakeOnlyMetrics = (
        calculateFakeOnlyDifficultyMetrics(
            predictionRecords=predictionsWithDifficulty,
        )
    )

    # --------------------------------------------------------------
    # Calculate secondary controlled binary metrics.
    # --------------------------------------------------------------

    controlledBinaryMetrics = (
        calculateControlledBinaryMetrics(
            predictionRecords=predictionsWithDifficulty,
        )
    )

    # --------------------------------------------------------------
    # Build reproducible threshold description.
    # --------------------------------------------------------------

    thresholdOutput = {
        "checkpoint": str(
            checkpointPath
        ),

        "fakeFolder": fakeFolder,

        "seed": seed,

        "balanced": balanced,

        "thresholdSource": (
            "training fake-image mask ratios only"
        ),

        "lowerQuantile": LOWER_QUANTILE,

        "upperQuantile": UPPER_QUANTILE,

        "q33": thresholds[
            "q33"
        ],

        "q67": thresholds[
            "q67"
        ],

        "trainingFakeCount": thresholds[
            "trainingFakeCount"
        ],

        "trainingGroupCounts": thresholds[
            "trainingGroupCounts"
        ],

        "rules": {
            "hard": (
                "maskRatio <= q33"
            ),

            "medium": (
                "q33 < maskRatio <= q67"
            ),

            "easy": (
                "maskRatio > q67"
            ),
        },
    }

    # --------------------------------------------------------------
    # Build final metrics output.
    # --------------------------------------------------------------

    difficultyMetricsOutput = {
        "checkpoint": str(
            checkpointPath
        ),

        "fakeFolder": fakeFolder,

        "seed": seed,

        "balanced": balanced,

        "thresholds": {
            "q33": thresholds[
                "q33"
            ],

            "q67": thresholds[
                "q67"
            ],
        },

        "testPredictionCounts": (
            predictionCounts
        ),

        "fakeOnlyMetrics": (
            fakeOnlyMetrics
        ),

        "controlledBinaryMetrics": (
            controlledBinaryMetrics
        ),
    }

    # --------------------------------------------------------------
    # Save Stage 6 outputs.
    # --------------------------------------------------------------

    saveJson(
        data=thresholdOutput,
        outputPath=thresholdsPath,
    )

    saveJson(
        data=difficultyMetricsOutput,
        outputPath=metricsPath,
    )

    savedPredictionsPath = (
        savePredictionsWithDifficultyCsv(
            records=predictionsWithDifficulty,
            originalFieldNames=predictionFieldNames,
            outputPath=predictionsWithDifficultyPath,
        )
    )

    # --------------------------------------------------------------
    # Print result summary.
    # --------------------------------------------------------------

    printDifficultySummary(
        thresholds=thresholds,
        fakeOnlyMetrics=fakeOnlyMetrics,
        controlledMetrics=controlledBinaryMetrics,
    )

    print("\n" + "=" * 88)
    print("STAGE 6 OUTPUT FILES")
    print("=" * 88)

    print(
        f"Difficulty thresholds     : "
        f"{thresholdsPath}"
    )

    print(
        f"Difficulty metrics        : "
        f"{metricsPath}"
    )

    print(
        f"Predictions + difficulty  : "
        f"{savedPredictionsPath}"
    )

    print("=" * 88)

    print(
        "\nStage 6 completed successfully."
    )


if __name__ == "__main__":
    main()