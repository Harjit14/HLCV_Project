from pathlib import Path
import argparse
import csv
import statistics

import torch
from PIL import Image

from projectstarter import (
    buildSamples,
    findProjectRoot,
    validateNoCrossSplitLeakage,
    validateSamples,
)

from src.util import (
    readCheckpoint,
    saveJson,
)


MASK_RATIO_FIELDS = [
    "imagePath",
    "originalId",
    "split",
    "generator",
    "manipulationType",
    "maskType",
    "maskPath",
    "maskMatchType",
    "cropSize",
    "variationId",
    "maskWidth",
    "maskHeight",
    "totalPixels",
    "manipulatedPixels",
    "maskRatio",
]


def parseArguments():
    """
    Parse command-line arguments for Stage 5 mask-ratio analysis.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Stage 5: Calculate manipulated-region mask ratios "
            "for TGIF fake images."
        )
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help=(
            "Path to the bestModel.pth checkpoint from the "
            "ResNet-18 baseline experiment."
        ),
    )

    parser.add_argument(
        "--root",
        type=str,
        default=None,
        help=(
            "Optional dataset root override. "
            "If omitted, the dataset root is discovered automatically."
        ),
    )

    parser.add_argument(
        "--maskThreshold",
        type=int,
        default=0,
        help=(
            "A grayscale mask pixel is considered manipulated when "
            "its value is greater than this threshold. Default: 0."
        ),
    )

    parser.add_argument(
        "--allowMetadataFallback",
        action="store_true",
        help=(
            "Allow fallback source/mask matches. By default, fallback "
            "metadata matching causes validation to fail."
        ),
    )

    return parser.parse_args()


def validateArguments(args):
    """
    Validate Stage 5 command-line arguments.
    """

    checkpointPath = Path(
        args.checkpoint
    )

    if not checkpointPath.exists():
        raise FileNotFoundError(
            f"Checkpoint does not exist: {checkpointPath}"
        )

    if not 0 <= args.maskThreshold <= 254:
        raise ValueError(
            "--maskThreshold must lie between 0 and 254."
        )


def normalizePathKey(pathValue):
    """
    Convert a path into a normalized absolute string.

    This is used when joining mask-ratio records with prediction records.
    """

    if pathValue is None:
        return ""

    pathString = str(pathValue).strip()

    if not pathString:
        return ""

    return str(
        Path(pathString)
        .expanduser()
        .resolve()
    )


def calculateMaskRatio(
    maskPath,
    threshold=0,
):
    """
    Calculate the manipulated-area ratio from one mask.

    A pixel is considered manipulated when:

        pixelValue > threshold

    The mask is read in its original resolution. It is not resized to 224x224.

    Returns a dictionary containing:

        maskWidth
        maskHeight
        totalPixels
        manipulatedPixels
        maskRatio
    """

    maskPath = Path(maskPath)

    if not maskPath.exists():
        raise FileNotFoundError(
            f"Mask file does not exist: {maskPath}"
        )

    with Image.open(maskPath) as mask:
        grayscaleMask = mask.convert("L")

        maskWidth, maskHeight = (
            grayscaleMask.size
        )

        pixelValues = list(
            grayscaleMask.getdata()
        )

    totalPixels = len(pixelValues)

    if totalPixels == 0:
        raise ValueError(
            f"Mask contains zero pixels: {maskPath}"
        )

    manipulatedPixels = sum(
        pixelValue > threshold
        for pixelValue in pixelValues
    )

    maskRatio = (
        manipulatedPixels
        / totalPixels
    )

    return {
        "maskWidth": maskWidth,
        "maskHeight": maskHeight,
        "totalPixels": totalPixels,
        "manipulatedPixels": manipulatedPixels,
        "maskRatio": maskRatio,
    }


def buildMaskRatioRecords(
    samplesBySplit,
    threshold=0,
):
    """
    Calculate mask ratios for every fake sample in every split.

    Real images are intentionally excluded because they do not have
    manipulated regions or ground-truth manipulation masks.
    """

    records = []

    for splitName in (
        "training",
        "validation",
        "testing",
    ):
        samples = samplesBySplit[
            splitName
        ]

        for sample in samples:
            if sample["label"] != 1:
                continue

            maskPath = sample.get(
                "maskPath"
            )

            if maskPath is None:
                raise ValueError(
                    "Fake sample has no maskPath:\n"
                    f"  imagePath={sample['imagePath']}"
                )

            ratioInfo = calculateMaskRatio(
                maskPath=maskPath,
                threshold=threshold,
            )

            record = {
                "imagePath": str(
                    sample["imagePath"]
                ),

                "originalId": str(
                    sample["originalId"]
                ),

                "split": sample[
                    "split"
                ],

                "generator": sample[
                    "generator"
                ],

                "manipulationType": sample[
                    "manipulationType"
                ],

                "maskType": sample[
                    "maskType"
                ],

                "maskPath": str(
                    sample["maskPath"]
                ),

                "maskMatchType": sample[
                    "maskMatchType"
                ],

                "cropSize": (
                    ""
                    if sample["cropSize"] is None
                    else sample["cropSize"]
                ),

                "variationId": (
                    ""
                    if sample["variationId"] is None
                    else sample["variationId"]
                ),

                "maskWidth": ratioInfo[
                    "maskWidth"
                ],

                "maskHeight": ratioInfo[
                    "maskHeight"
                ],

                "totalPixels": ratioInfo[
                    "totalPixels"
                ],

                "manipulatedPixels": ratioInfo[
                    "manipulatedPixels"
                ],

                "maskRatio": ratioInfo[
                    "maskRatio"
                ],
            }

            records.append(record)

    if not records:
        raise ValueError(
            "No fake-image mask-ratio records were created."
        )

    return records


def validateMaskRatioRecords(
    records,
):
    """
    Validate calculated mask-ratio records.
    """

    if not records:
        raise ValueError(
            "No mask-ratio records were provided."
        )

    errors = []

    seenImagePaths = set()

    for index, record in enumerate(
        records
    ):
        missingFields = [
            field
            for field in MASK_RATIO_FIELDS
            if field not in record
        ]

        if missingFields:
            errors.append(
                f"Record {index} is missing fields: "
                + ", ".join(
                    missingFields
                )
            )

            continue

        imagePathKey = normalizePathKey(
            record["imagePath"]
        )

        if imagePathKey in seenImagePaths:
            errors.append(
                "Duplicate fake-image path in "
                f"mask-ratio records: {imagePathKey}"
            )

        seenImagePaths.add(
            imagePathKey
        )

        ratio = record[
            "maskRatio"
        ]

        if not 0.0 <= ratio <= 1.0:
            errors.append(
                f"Record {index} has invalid "
                f"maskRatio={ratio}."
            )

        if record["totalPixels"] <= 0:
            errors.append(
                f"Record {index} has "
                f"totalPixels={record['totalPixels']}."
            )

        if (
            record["manipulatedPixels"]
            < 0
        ):
            errors.append(
                f"Record {index} has negative "
                "manipulatedPixels."
            )

        if (
            record["manipulatedPixels"]
            > record["totalPixels"]
        ):
            errors.append(
                f"Record {index} has more manipulated "
                "pixels than total pixels."
            )

    if errors:
        raise ValueError(
            "Mask-ratio validation failed:\n  - "
            + "\n  - ".join(errors)
        )


def saveMaskRatiosCsv(
    records,
    outputPath,
):
    """
    Save all fake-image mask ratios to CSV.
    """

    validateMaskRatioRecords(
        records
    )

    outputPath = Path(
        outputPath
    )

    outputPath.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with outputPath.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csvFile:
        writer = csv.DictWriter(
            csvFile,
            fieldnames=MASK_RATIO_FIELDS,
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
                    for field in MASK_RATIO_FIELDS
                }
            )

    return outputPath


def buildMaskRatioSummary(
    records,
    threshold,
):
    """
    Build summary statistics for mask ratios.

    Statistics are calculated separately for:
        training
        validation
        testing
    """

    summary = {
        "maskThreshold": threshold,
        "manipulatedPixelRule": (
            f"pixelValue > {threshold}"
        ),
        "splits": {},
    }

    for splitName in (
        "training",
        "validation",
        "testing",
    ):
        splitRatios = [
            float(
                record["maskRatio"]
            )
            for record in records
            if record["split"] == splitName
        ]

        if not splitRatios:
            summary["splits"][
                splitName
            ] = {
                "count": 0,
                "minimum": None,
                "maximum": None,
                "mean": None,
                "median": None,
            }

            continue

        summary["splits"][
            splitName
        ] = {
            "count": len(
                splitRatios
            ),

            "minimum": min(
                splitRatios
            ),

            "maximum": max(
                splitRatios
            ),

            "mean": statistics.mean(
                splitRatios
            ),

            "median": statistics.median(
                splitRatios
            ),
        }

    summary["totalFakeSamples"] = len(
        records
    )

    return summary


def readPredictionsCsv(
    predictionsPath,
):
    """
    Read the Stage 4 predictions.csv file.
    """

    predictionsPath = Path(
        predictionsPath
    )

    if not predictionsPath.exists():
        raise FileNotFoundError(
            "Stage 4 predictions.csv does not exist: "
            f"{predictionsPath}"
        )

    with predictionsPath.open(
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
            "predictions.csv contains no prediction rows."
        )

    requiredFields = [
        "imagePath",
        "trueLabel",
        "predictedLabel",
        "fakeProbability",
    ]

    missingFields = [
        field
        for field in requiredFields
        if field not in fieldNames
    ]

    if missingFields:
        raise ValueError(
            "predictions.csv is missing required fields: "
            + ", ".join(
                missingFields
            )
        )

    return records, fieldNames


def buildMaskRatioLookup(
    maskRatioRecords,
    splitName="testing",
):
    """
    Create imagePath -> maskRatio mapping for one split.
    """

    lookup = {}

    for record in maskRatioRecords:
        if record["split"] != splitName:
            continue

        imagePathKey = normalizePathKey(
            record["imagePath"]
        )

        if imagePathKey in lookup:
            raise ValueError(
                "Duplicate imagePath found while building "
                "mask-ratio lookup:\n"
                f"  {imagePathKey}"
            )

        lookup[imagePathKey] = float(
            record["maskRatio"]
        )

    return lookup


def mergePredictionsWithMaskRatios(
    predictionRecords,
    maskRatioRecords,
):
    """
    Add maskRatio to Stage 4 test predictions.

    Rules:
        real image:
            maskRatio = ""

        fake image:
            maskRatio must exist in the testing mask-ratio lookup
    """

    testMaskRatioLookup = (
        buildMaskRatioLookup(
            maskRatioRecords=maskRatioRecords,
            splitName="testing",
        )
    )

    mergedRecords = []

    missingFakeMatches = []

    for record in predictionRecords:
        mergedRecord = dict(
            record
        )

        trueLabel = int(
            record["trueLabel"]
        )

        imagePathKey = normalizePathKey(
            record["imagePath"]
        )

        if trueLabel == 0:
            mergedRecord[
                "maskRatio"
            ] = ""

        elif trueLabel == 1:
            if (
                imagePathKey
                not in testMaskRatioLookup
            ):
                missingFakeMatches.append(
                    imagePathKey
                )

                mergedRecord[
                    "maskRatio"
                ] = ""

            else:
                mergedRecord[
                    "maskRatio"
                ] = testMaskRatioLookup[
                    imagePathKey
                ]

        else:
            raise ValueError(
                "Unexpected trueLabel in predictions.csv: "
                f"{trueLabel}"
            )

        mergedRecords.append(
            mergedRecord
        )

    if missingFakeMatches:
        preview = "\n  ".join(
            missingFakeMatches[:10]
        )

        raise ValueError(
            "Some fake prediction records could not be matched "
            "to testing mask ratios.\n"
            f"Missing count: {len(missingFakeMatches)}\n"
            f"First missing paths:\n  {preview}"
        )

    return mergedRecords


def savePredictionsWithMaskRatioCsv(
    records,
    originalFieldNames,
    outputPath,
):
    """
    Save Stage 4 prediction records enriched with maskRatio.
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

    if "maskRatio" not in fieldNames:
        fieldNames.append(
            "maskRatio"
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


def printMaskRatioSummary(
    summary,
):
    """
    Print Stage 5 mask-ratio summary.
    """

    print("\n" + "=" * 88)
    print("STAGE 5 — MASK-RATIO SUMMARY")
    print("=" * 88)

    print(
        f"Mask threshold            : "
        f"{summary['maskThreshold']}"
    )

    print(
        f"Manipulated-pixel rule    : "
        f"{summary['manipulatedPixelRule']}"
    )

    print(
        f"Total fake samples        : "
        f"{summary['totalFakeSamples']}"
    )

    for splitName in (
        "training",
        "validation",
        "testing",
    ):
        splitSummary = summary[
            "splits"
        ][splitName]

        print("\n" + "-" * 88)
        print(
            f"SPLIT: {splitName.upper()}"
        )
        print("-" * 88)

        print(
            f"Fake mask count           : "
            f"{splitSummary['count']}"
        )

        if splitSummary["count"] == 0:
            continue

        print(
            f"Minimum mask ratio        : "
            f"{splitSummary['minimum']:.6f}"
        )

        print(
            f"Maximum mask ratio        : "
            f"{splitSummary['maximum']:.6f}"
        )

        print(
            f"Mean mask ratio           : "
            f"{splitSummary['mean']:.6f}"
        )

        print(
            f"Median mask ratio         : "
            f"{splitSummary['median']:.6f}"
        )

    print("=" * 88)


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

    # Stage 5 does not perform model inference.
    # The checkpoint is read on CPU only to recover experiment metadata.
    checkpoint = readCheckpoint(
        checkpointPath=checkpointPath,
        device=torch.device("cpu"),
    )

    metadata = checkpoint.get(
        "metadata",
        {},
    )

    requiredMetadataFields = [
        "resolvedFakeFolder",
        "seed",
        "balanced",
    ]

    missingMetadataFields = [
        field
        for field in requiredMetadataFields
        if field not in metadata
    ]

    if missingMetadataFields:
        raise ValueError(
            "Checkpoint metadata is missing required fields: "
            + ", ".join(
                missingMetadataFields
            )
        )

    fakeFolder = metadata[
        "resolvedFakeFolder"
    ]

    seed = int(
        metadata["seed"]
    )

    balanced = bool(
        metadata["balanced"]
    )

    rootPath = (
        Path(args.root).resolve()
        if args.root is not None
        else findProjectRoot()
    )

    print("\n" + "=" * 88)
    print("STAGE 5 — MASK-RATIO CALCULATION")
    print("=" * 88)

    print(
        f"Checkpoint                : "
        f"{checkpointPath}"
    )

    print(
        f"Dataset root              : "
        f"{rootPath}"
    )

    print(
        f"Fake dataset              : "
        f"{fakeFolder}"
    )

    print(
        f"Balanced dataset          : "
        f"{balanced}"
    )

    print(
        f"Sampling seed             : "
        f"{seed}"
    )

    print(
        f"Mask threshold            : "
        f"{args.maskThreshold}"
    )

    print("=" * 88)

    # --------------------------------------------------------------
    # Rebuild the exact same dataset configuration used for training.
    # --------------------------------------------------------------

    (
        samplesBySplit,
        countsBySplit,
        datasetInfo,
    ) = buildSamples(
        rootPath=rootPath,
        fakeFolderName=fakeFolder,
        balanced=balanced,
        seed=seed,
    )

    validateSamples(
        samplesBySplit=samplesBySplit,
        countsBySplit=countsBySplit,
        fakeFolderName=fakeFolder,
        fakePath=datasetInfo["fakePath"],
        allowMetadataFallback=args.allowMetadataFallback,
    )

    validateNoCrossSplitLeakage(
        samplesBySplit
    )

    print(
        "\nDataset reconstruction and validation "
        "passed successfully."
    )

    # --------------------------------------------------------------
    # Calculate one mask-ratio record for every fake sample.
    # --------------------------------------------------------------

    maskRatioRecords = buildMaskRatioRecords(
        samplesBySplit=samplesBySplit,
        threshold=args.maskThreshold,
    )

    validateMaskRatioRecords(
        maskRatioRecords
    )

    # --------------------------------------------------------------
    # Build and print summary statistics.
    # --------------------------------------------------------------

    maskRatioSummary = (
        buildMaskRatioSummary(
            records=maskRatioRecords,
            threshold=args.maskThreshold,
        )
    )

    printMaskRatioSummary(
        maskRatioSummary
    )

    # --------------------------------------------------------------
    # Define Stage 5 output files.
    # --------------------------------------------------------------

    maskRatiosPath = (
        experimentPath
        / "maskRatios.csv"
    )

    maskRatioSummaryPath = (
        experimentPath
        / "maskRatioSummary.json"
    )

    predictionsPath = (
        experimentPath
        / "predictions.csv"
    )

    predictionsWithMaskRatioPath = (
        experimentPath
        / "predictionsWithMaskRatio.csv"
    )

    # --------------------------------------------------------------
    # Save all fake-image mask ratios from all splits.
    # --------------------------------------------------------------

    savedMaskRatiosPath = (
        saveMaskRatiosCsv(
            records=maskRatioRecords,
            outputPath=maskRatiosPath,
        )
    )

    # --------------------------------------------------------------
    # Save mask-ratio summary.
    # --------------------------------------------------------------

    saveJson(
        data=maskRatioSummary,
        outputPath=maskRatioSummaryPath,
    )

    # --------------------------------------------------------------
    # Enrich Stage 4 testing predictions with maskRatio.
    # --------------------------------------------------------------

    (
        predictionRecords,
        predictionFieldNames,
    ) = readPredictionsCsv(
        predictionsPath=predictionsPath,
    )

    mergedPredictions = (
        mergePredictionsWithMaskRatios(
            predictionRecords=predictionRecords,
            maskRatioRecords=maskRatioRecords,
        )
    )

    savedPredictionsWithRatioPath = (
        savePredictionsWithMaskRatioCsv(
            records=mergedPredictions,
            originalFieldNames=predictionFieldNames,
            outputPath=predictionsWithMaskRatioPath,
        )
    )

    # --------------------------------------------------------------
    # Final output summary.
    # --------------------------------------------------------------

    print("\n" + "=" * 88)
    print("STAGE 5 OUTPUT FILES")
    print("=" * 88)

    print(
        f"Mask ratios               : "
        f"{savedMaskRatiosPath}"
    )

    print(
        f"Mask-ratio summary        : "
        f"{maskRatioSummaryPath}"
    )

    print(
        f"Predictions + mask ratio  : "
        f"{savedPredictionsWithRatioPath}"
    )

    print(
        f"Total fake mask records   : "
        f"{len(maskRatioRecords)}"
    )

    print(
        f"Total prediction rows     : "
        f"{len(mergedPredictions)}"
    )

    print("=" * 88)

    print(
        "\nStage 5 completed successfully."
    )


if __name__ == "__main__":
    main()