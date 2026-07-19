from pathlib import Path
import argparse
import csv

import torch
from torch import nn
from torch.utils.data import DataLoader

from projectstarter import (
    TgifBinaryDataset,
    buildSamples,
    findProjectRoot,
    seedWorker,
    validateNoCrossSplitLeakage,
    validateSamples,
)

from src.baseline.corruptions import (
    CORRUPTION_CONFIGS,
    buildCorruptionTransform,
    getAvailableCorruptions,
)

from src.baseline.engine import (
    evaluateModelWithPredictions,
)

from src.baseline.model import (
    buildResNet18,
)

from src.util import (
    loadCheckpoint,
    readCheckpoint,
    saveJson,
    setSeed,
)


SUMMARY_FIELDS = [
    "corruption",
    "corruptionType",
    "severity",
    "loss",
    "accuracy",
    "balancedAccuracy",
    "precision",
    "recall",
    "realRecall",
    "f1",
    "auroc",
    "truePositive",
    "trueNegative",
    "falsePositive",
    "falseNegative",
    "sampleCount",
]


PREDICTION_FIELDS = [
    "corruption",
    "corruptionType",
    "severity",
    "imagePath",
    "originalId",
    "trueLabel",
    "predictedLabel",
    "fakeProbability",
    "generator",
    "manipulationType",
    "maskType",
    "maskPath",
    "cropSize",
    "variationId",
    "split",
    "fakeFolder",
    "sourceImagePath",
    "sourceMatchType",
    "maskMatchType",
]


def parseArguments():
    """
    Parse command-line arguments for Stage 7 robustness evaluation.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Stage 7: Evaluate corruption robustness of a trained "
            "ResNet-18 baseline."
        )
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to bestModel.pth.",
    )

    parser.add_argument(
        "--root",
        type=str,
        default=None,
        help=(
            "Optional dataset root. If omitted, the root is discovered "
            "through projectstarter.findProjectRoot()."
        ),
    )

    parser.add_argument(
        "--batchSize",
        type=int,
        default=None,
        help=(
            "Optional batch size override. If omitted, the checkpoint "
            "metadata batch size is used when available."
        ),
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=(
            "Optional DataLoader worker override. If omitted, the checkpoint "
            "metadata worker count is used when available."
        ),
    )

    parser.add_argument(
        "--corruptions",
        nargs="+",
        default=[
            "clean",
            "jpeg90",
            "jpeg70",
            "jpeg50",
            "jpeg30",
            "blur",
            "noise",
        ],
        help=(
            "Corruption conditions to evaluate. Available: "
            + ", ".join(
                getAvailableCorruptions()
            )
        ),
    )

    parser.add_argument(
        "--allowMetadataFallback",
        action="store_true",
        help=(
            "Allow fallback source/mask matches. Use only after inspecting "
            "why exact matches are unavailable."
        ),
    )

    parser.add_argument(
        "--outputPrefix",
        type=str,
        default="robustness",
        help=(
            "Prefix for Stage 7 output files. Default: robustness."
        ),
    )

    return parser.parse_args()


def validateArguments(args):
    """
    Validate command-line arguments.
    """

    checkpointPath = Path(
        args.checkpoint
    )

    if not checkpointPath.exists():
        raise FileNotFoundError(
            f"Checkpoint does not exist: {checkpointPath}"
        )

    if args.batchSize is not None and args.batchSize <= 0:
        raise ValueError(
            "--batchSize must be greater than zero."
        )

    if args.workers is not None and args.workers < 0:
        raise ValueError(
            "--workers must be zero or greater."
        )

    unknownCorruptions = [
        corruption
        for corruption in args.corruptions
        if corruption not in CORRUPTION_CONFIGS
    ]

    if unknownCorruptions:
        raise ValueError(
            "Unknown corruption names: "
            + ", ".join(
                unknownCorruptions
            )
            + "\nAvailable corruptions: "
            + ", ".join(
                getAvailableCorruptions()
            )
        )


def buildRobustnessLoader(
    testSamples,
    corruptionName,
    batchSize,
    workers,
    seed,
    pinMemory,
):
    """
    Build one metadata-aware testing DataLoader for a corruption condition.
    """

    transform = buildCorruptionTransform(
        corruptionName
    )

    dataset = TgifBinaryDataset(
        samples=testSamples,
        transform=transform,
        returnMetadata=True,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader = DataLoader(
        dataset,
        batch_size=batchSize,
        shuffle=False,
        num_workers=workers,
        pin_memory=pinMemory,
        worker_init_fn=seedWorker,
        generator=generator,
    )

    return dataset, loader


def addCorruptionMetadataToPredictions(
    predictionRecords,
    corruptionName,
):
    """
    Add corruption information to every prediction record.
    """

    config = CORRUPTION_CONFIGS[
        corruptionName
    ]

    enrichedRecords = []

    for record in predictionRecords:
        enrichedRecord = {
            "corruption": corruptionName,
            "corruptionType": config["type"],
            "severity": config["severity"],
        }

        enrichedRecord.update(
            record
        )

        enrichedRecords.append(
            enrichedRecord
        )

    return enrichedRecords


def buildSummaryRow(
    corruptionName,
    metrics,
):
    """
    Convert metrics for one corruption condition into a CSV row.
    """

    config = CORRUPTION_CONFIGS[
        corruptionName
    ]

    return {
        "corruption": corruptionName,
        "corruptionType": config["type"],
        "severity": config["severity"],

        "loss": metrics.get(
            "loss",
            "",
        ),

        "accuracy": metrics.get(
            "accuracy",
            "",
        ),

        "balancedAccuracy": metrics.get(
            "balancedAccuracy",
            "",
        ),

        "precision": metrics.get(
            "precision",
            "",
        ),

        "recall": metrics.get(
            "recall",
            "",
        ),

        "realRecall": metrics.get(
            "realRecall",
            "",
        ),

        "f1": metrics.get(
            "f1",
            "",
        ),

        "auroc": metrics.get(
            "auroc",
            "",
        ),

        "truePositive": metrics.get(
            "truePositive",
            "",
        ),

        "trueNegative": metrics.get(
            "trueNegative",
            "",
        ),

        "falsePositive": metrics.get(
            "falsePositive",
            "",
        ),

        "falseNegative": metrics.get(
            "falseNegative",
            "",
        ),

        "sampleCount": metrics.get(
            "sampleCount",
            "",
        ),
    }


def saveSummaryCsv(
    summaryRows,
    outputPath,
):
    """
    Save robustness summary metrics to CSV.
    """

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
            fieldnames=SUMMARY_FIELDS,
            extrasaction="ignore",
        )

        writer.writeheader()

        for row in summaryRows:
            writer.writerow(
                {
                    field: row.get(
                        field,
                        "",
                    )
                    for field in SUMMARY_FIELDS
                }
            )

    return outputPath


def saveRobustnessPredictionsCsv(
    predictionRows,
    outputPath,
):
    """
    Save one prediction row per image per corruption.
    """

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
            fieldnames=PREDICTION_FIELDS,
            extrasaction="ignore",
        )

        writer.writeheader()

        for row in predictionRows:
            writer.writerow(
                {
                    field: row.get(
                        field,
                        "",
                    )
                    for field in PREDICTION_FIELDS
                }
            )

    return outputPath


def printRobustnessTable(summaryRows):
    """
    Print a compact robustness result table.
    """

    print("\n" + "=" * 88)
    print("STAGE 7 — CORRUPTION ROBUSTNESS SUMMARY")
    print("=" * 88)

    header = (
        f"{'corruption':<12} "
        f"{'acc':>8} "
        f"{'balAcc':>8} "
        f"{'fakeRec':>8} "
        f"{'F1':>8} "
        f"{'AUROC':>8}"
    )

    print(header)
    print("-" * len(header))

    for row in summaryRows:
        print(
            f"{row['corruption']:<12} "
            f"{float(row['accuracy']):>8.4f} "
            f"{float(row['balancedAccuracy']):>8.4f} "
            f"{float(row['recall']):>8.4f} "
            f"{float(row['f1']):>8.4f} "
            f"{float(row['auroc']):>8.4f}"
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

    experimentPath = checkpointPath.parent

    device = (
        torch.device("cuda")
        if torch.cuda.is_available()
        else torch.device("cpu")
    )

    checkpoint = readCheckpoint(
        checkpointPath=checkpointPath,
        device=device,
    )

    metadata = checkpoint.get(
        "metadata",
        {},
    )

    requiredMetadataFields = [
        "resolvedFakeFolder",
        "seed",
        "balanced",
        "pretrained",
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

    pretrainedDuringTraining = bool(
        metadata["pretrained"]
    )

    batchSize = (
        args.batchSize
        if args.batchSize is not None
        else int(
            metadata.get(
                "batchSize",
                32,
            )
        )
    )

    workers = (
        args.workers
        if args.workers is not None
        else int(
            metadata.get(
                "workers",
                4,
            )
        )
    )

    setSeed(
        seed
    )

    pinMemory = (
        device.type == "cuda"
    )

    rootPath = (
        Path(args.root).resolve()
        if args.root is not None
        else findProjectRoot()
    )

    print("\n" + "=" * 88)
    print("STAGE 7 — CORRUPTION ROBUSTNESS EVALUATION")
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
        f"Seed                      : "
        f"{seed}"
    )

    print(
        f"Batch size                : "
        f"{batchSize}"
    )

    print(
        f"Workers                   : "
        f"{workers}"
    )

    print(
        f"Device                    : "
        f"{device}"
    )

    print(
        f"Pretrained during train   : "
        f"{pretrainedDuringTraining}"
    )

    print(
        f"Corruptions               : "
        f"{', '.join(args.corruptions)}"
    )

    print("=" * 88)

    # --------------------------------------------------------------
    # Rebuild the same dataset configuration used for baseline training.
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

    testSamples = samplesBySplit[
        "testing"
    ]

    if not testSamples:
        raise ValueError(
            "Testing split contains zero samples."
        )

    print(
        f"\nTesting samples           : "
        f"{len(testSamples)}"
    )

    # --------------------------------------------------------------
    # Build and load model.
    # --------------------------------------------------------------

    model = buildResNet18(
        device=device,
        pretrained=False,
        numClasses=2,
        useDataParallel=True,
    )

    loadedCheckpoint = loadCheckpoint(
        model=model,
        checkpointPath=checkpointPath,
        device=device,
    )

    criterion = nn.CrossEntropyLoss()

    print(
        f"Loaded checkpoint epoch   : "
        f"{loadedCheckpoint['epoch']}"
    )

    print(
        f"Best validation AUROC     : "
        f"{loadedCheckpoint['bestValAuroc']:.4f}"
    )

    # --------------------------------------------------------------
    # Evaluate each corruption condition.
    # --------------------------------------------------------------

    allMetrics = {}

    summaryRows = []

    allPredictionRows = []

    for corruptionName in args.corruptions:
        print("\n" + "-" * 88)
        print(
            f"Evaluating corruption: "
            f"{corruptionName}"
        )
        print("-" * 88)

        corruptionSeed = (
            seed
            + abs(
                hash(corruptionName)
            ) % 100000
        )

        setSeed(
            corruptionSeed
        )

        (
            testDataset,
            testLoader,
        ) = buildRobustnessLoader(
            testSamples=testSamples,
            corruptionName=corruptionName,
            batchSize=batchSize,
            workers=workers,
            seed=corruptionSeed,
            pinMemory=pinMemory,
        )

        (
            metrics,
            predictionRecords,
        ) = evaluateModelWithPredictions(
            model=model,
            loader=testLoader,
            criterion=criterion,
            device=device,
        )

        if len(predictionRecords) != len(testDataset):
            raise RuntimeError(
                "Prediction count does not match dataset size "
                f"for corruption={corruptionName}: "
                f"predictions={len(predictionRecords)}, "
                f"samples={len(testDataset)}"
            )

        enrichedPredictions = (
            addCorruptionMetadataToPredictions(
                predictionRecords=predictionRecords,
                corruptionName=corruptionName,
            )
        )

        allPredictionRows.extend(
            enrichedPredictions
        )

        allMetrics[
            corruptionName
        ] = metrics

        summaryRow = buildSummaryRow(
            corruptionName=corruptionName,
            metrics=metrics,
        )

        summaryRows.append(
            summaryRow
        )

        print(
            f"Accuracy                  : "
            f"{metrics['accuracy']:.4f}"
        )

        print(
            f"Balanced accuracy         : "
            f"{metrics['balancedAccuracy']:.4f}"
        )

        print(
            f"Fake recall               : "
            f"{metrics['recall']:.4f}"
        )

        print(
            f"F1                        : "
            f"{metrics['f1']:.4f}"
        )

        print(
            f"AUROC                     : "
            f"{metrics['auroc']:.4f}"
        )

    # --------------------------------------------------------------
    # Save outputs.
    # --------------------------------------------------------------

    metricsOutputPath = (
        experimentPath
        / f"{args.outputPrefix}Metrics.json"
    )

    summaryOutputPath = (
        experimentPath
        / f"{args.outputPrefix}Summary.csv"
    )

    predictionsOutputPath = (
        experimentPath
        / f"{args.outputPrefix}Predictions.csv"
    )

    metricsPayload = {
        "checkpoint": str(
            checkpointPath
        ),

        "checkpointEpoch": loadedCheckpoint[
            "epoch"
        ],

        "bestValidationAuroc": loadedCheckpoint[
            "bestValAuroc"
        ],

        "fakeFolder": fakeFolder,

        "seed": seed,

        "balanced": balanced,

        "pretrainedDuringTraining": pretrainedDuringTraining,

        "testSampleCount": len(
            testSamples
        ),

        "corruptions": args.corruptions,

        "corruptionConfigs": {
            corruptionName: CORRUPTION_CONFIGS[
                corruptionName
            ]
            for corruptionName in args.corruptions
        },

        "metricsByCorruption": allMetrics,
    }

    saveJson(
        data=metricsPayload,
        outputPath=metricsOutputPath,
    )

    savedSummaryPath = saveSummaryCsv(
        summaryRows=summaryRows,
        outputPath=summaryOutputPath,
    )

    savedPredictionsPath = saveRobustnessPredictionsCsv(
        predictionRows=allPredictionRows,
        outputPath=predictionsOutputPath,
    )

    printRobustnessTable(
        summaryRows
    )

    print("\n" + "=" * 88)
    print("STAGE 7 OUTPUT FILES")
    print("=" * 88)

    print(
        f"Robustness metrics        : "
        f"{metricsOutputPath}"
    )

    print(
        f"Robustness summary        : "
        f"{savedSummaryPath}"
    )

    print(
        f"Robustness predictions    : "
        f"{savedPredictionsPath}"
    )

    print("=" * 88)

    print(
        "\nStage 7 completed successfully."
    )


if __name__ == "__main__":
    main()