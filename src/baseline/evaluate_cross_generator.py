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
    buildCorruptionTransform,
)

from src.baseline.engine import (
    evaluateModelWithPredictions,
)

from src.baseline.model import (
    buildResNet18,
)

from src.util import (
    getDevice,
    loadCheckpoint,
    readCheckpoint,
    sanitizeName,
    saveJson,
    setSeed,
)


SUMMARY_FIELDS = [
    "trainGenerator",
    "testGenerator",
    "evaluationType",
    "sampleCount",
    "realCount",
    "fakeCount",
    "loss",
    "accuracy",
    "balancedAccuracy",
    "precision",
    "fakeRecall",
    "realRecall",
    "f1",
    "auroc",
    "truePositive",
    "trueNegative",
    "falsePositive",
    "falseNegative",
]


PREDICTION_FIELDS = [
    "trainGenerator",
    "testGenerator",
    "evaluationType",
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
    Parse Stage 9 command-line arguments.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Stage 9: Evaluate cross-generator generalization "
            "of a trained ResNet-18 detector."
        )
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help=(
            "Path to the Stage 3 bestModel.pth checkpoint. "
            "The source generator is recovered from checkpoint metadata."
        ),
    )

    parser.add_argument(
        "--targetGenerator",
        type=str,
        required=True,
        help=(
            "Unseen fake generator used for cross-generator testing, "
            "for example sdxl-fr."
        ),
    )

    parser.add_argument(
        "--root",
        type=str,
        default=None,
        help=(
            "Optional dataset root override. If omitted, "
            "findProjectRoot() is used."
        ),
    )

    parser.add_argument(
        "--batchSize",
        type=int,
        default=None,
        help=(
            "Optional evaluation batch-size override. "
            "Otherwise the checkpoint value is reused."
        ),
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=(
            "Optional DataLoader worker override. "
            "Otherwise the checkpoint value is reused."
        ),
    )

    parser.add_argument(
        "--allowMetadataFallback",
        action="store_true",
        help=(
            "Allow previously inspected fallback source/mask matches."
        ),
    )

    parser.add_argument(
        "--outputDir",
        type=str,
        default=None,
        help=(
            "Optional output directory. By default, results are stored "
            "inside the source checkpoint experiment directory."
        ),
    )

    return parser.parse_args()


def parseBoolean(value):
    """
    Robustly convert checkpoint metadata values to bool.
    """

    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float)):
        return bool(value)

    if isinstance(value, str):
        normalized = value.strip().lower()

        if normalized in {
            "true",
            "1",
            "yes",
            "y",
        }:
            return True

        if normalized in {
            "false",
            "0",
            "no",
            "n",
        }:
            return False

    raise ValueError(
        f"Cannot convert metadata value to boolean: {value!r}"
    )


def getMetadataValue(
    metadata,
    candidateNames,
    required=True,
    default=None,
):
    """
    Read one metadata field while supporting a small set of known aliases.
    """

    for fieldName in candidateNames:
        if fieldName in metadata:
            return metadata[fieldName]

    if required:
        raise ValueError(
            "Checkpoint metadata is missing required field. "
            f"Expected one of: {candidateNames}"
        )

    return default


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

    if not args.targetGenerator.strip():
        raise ValueError(
            "--targetGenerator cannot be empty."
        )


def buildEvaluationLoader(
    testSamples,
    batchSize,
    workers,
    seed,
    pinMemory,
):
    """
    Build a deterministic clean evaluation DataLoader.

    We reuse the exact clean transform already used in Stage 7:
        Resize to 224 x 224
        ToTensor
        ImageNet normalization
    """

    cleanTransform = buildCorruptionTransform(
        "clean"
    )

    dataset = TgifBinaryDataset(
        samples=testSamples,
        transform=cleanTransform,
        returnMetadata=True,
    )

    generator = torch.Generator()

    generator.manual_seed(
        seed
    )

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


def collectOriginalIds(
    samples,
    label=None,
):
    """
    Collect unique original IDs.

    label:
        None -> all samples
        0    -> real samples only
        1    -> fake samples only
    """

    originalIds = set()

    for sample in samples:
        if label is not None:
            if int(sample["label"]) != int(label):
                continue

        originalId = str(
            sample["originalId"]
        )

        originalIds.add(
            originalId
        )

    return originalIds


def validateCrossGeneratorLeakage(
    sourceSamplesBySplit,
    targetSamplesBySplit,
):
    """
    Ensure target testing images do not share underlying original IDs with
    source training or source validation images.

    Source testing and target testing are allowed to overlap because both are
    evaluation sets and overlap is useful for controlled cross-generator
    comparison.
    """

    sourceDevelopmentIds = (
        collectOriginalIds(
            sourceSamplesBySplit["training"]
        )
        |
        collectOriginalIds(
            sourceSamplesBySplit["validation"]
        )
    )

    targetTestIds = collectOriginalIds(
        targetSamplesBySplit["testing"]
    )

    leakedIds = (
        sourceDevelopmentIds
        & targetTestIds
    )

    if leakedIds:
        exampleIds = sorted(
            leakedIds
        )[:20]

        raise RuntimeError(
            "Cross-generator leakage detected.\n"
            "Some target testing original IDs also occur in source "
            "training or validation data.\n"
            f"Leakage count: {len(leakedIds)}\n"
            f"Example IDs: {exampleIds}"
        )

    print(
        "\nCross-generator leakage check passed successfully."
    )


def buildOverlapSummary(
    sourceTestSamples,
    targetTestSamples,
):
    """
    Describe how much source and target testing data overlap in underlying
    original IDs.

    This is not leakage because both sets are evaluation-only.
    """

    sourceAllIds = collectOriginalIds(
        sourceTestSamples
    )

    targetAllIds = collectOriginalIds(
        targetTestSamples
    )

    sourceFakeIds = collectOriginalIds(
        sourceTestSamples,
        label=1,
    )

    targetFakeIds = collectOriginalIds(
        targetTestSamples,
        label=1,
    )

    commonAllIds = (
        sourceAllIds
        & targetAllIds
    )

    commonFakeIds = (
        sourceFakeIds
        & targetFakeIds
    )

    return {
        "sourceTestUniqueOriginalIds": len(
            sourceAllIds
        ),

        "targetTestUniqueOriginalIds": len(
            targetAllIds
        ),

        "commonTestOriginalIds": len(
            commonAllIds
        ),

        "sourceFakeUniqueOriginalIds": len(
            sourceFakeIds
        ),

        "targetFakeUniqueOriginalIds": len(
            targetFakeIds
        ),

        "commonFakeOriginalIds": len(
            commonFakeIds
        ),
    }


def getMetric(
    metrics,
    candidateNames,
    default="",
):
    """
    Read one metric while allowing common key-name aliases.
    """

    for fieldName in candidateNames:
        if fieldName in metrics:
            return metrics[fieldName]

    return default


def buildSummaryRow(
    trainGenerator,
    testGenerator,
    evaluationType,
    metrics,
    predictionRecords,
):
    """
    Build one summary row for either the in-domain or cross-generator test.
    """

    realCount = sum(
        int(record["trueLabel"]) == 0
        for record in predictionRecords
    )

    fakeCount = sum(
        int(record["trueLabel"]) == 1
        for record in predictionRecords
    )

    return {
        "trainGenerator": trainGenerator,

        "testGenerator": testGenerator,

        "evaluationType": evaluationType,

        "sampleCount": len(
            predictionRecords
        ),

        "realCount": realCount,

        "fakeCount": fakeCount,

        "loss": getMetric(
            metrics,
            ["loss"],
        ),

        "accuracy": getMetric(
            metrics,
            ["accuracy"],
        ),

        "balancedAccuracy": getMetric(
            metrics,
            ["balancedAccuracy"],
        ),

        "precision": getMetric(
            metrics,
            ["precision"],
        ),

        "fakeRecall": getMetric(
            metrics,
            [
                "recall",
                "fakeRecall",
            ],
        ),

        "realRecall": getMetric(
            metrics,
            ["realRecall"],
        ),

        "f1": getMetric(
            metrics,
            ["f1"],
        ),

        "auroc": getMetric(
            metrics,
            ["auroc"],
        ),

        "truePositive": getMetric(
            metrics,
            [
                "truePositive",
                "tp",
            ],
        ),

        "trueNegative": getMetric(
            metrics,
            [
                "trueNegative",
                "tn",
            ],
        ),

        "falsePositive": getMetric(
            metrics,
            [
                "falsePositive",
                "fp",
            ],
        ),

        "falseNegative": getMetric(
            metrics,
            [
                "falseNegative",
                "fn",
            ],
        ),
    }


def enrichPredictions(
    predictionRecords,
    trainGenerator,
    testGenerator,
    evaluationType,
):
    """
    Add Stage 9 experiment metadata to each prediction record.
    """

    enrichedRecords = []

    for record in predictionRecords:
        enrichedRecord = {
            "trainGenerator": trainGenerator,
            "testGenerator": testGenerator,
            "evaluationType": evaluationType,
        }

        enrichedRecord.update(
            record
        )

        enrichedRecords.append(
            enrichedRecord
        )

    return enrichedRecords


def buildGeneralizationDrops(
    inDomainMetrics,
    crossGeneratorMetrics,
):
    """
    Calculate:

        drop = in-domain metric - cross-generator metric

    Positive drop:
        cross-generator performance is worse.

    Negative drop:
        target performance is better.
    """

    metricDefinitions = {
        "accuracy": [
            "accuracy",
        ],

        "balancedAccuracy": [
            "balancedAccuracy",
        ],

        "precision": [
            "precision",
        ],

        "fakeRecall": [
            "recall",
            "fakeRecall",
        ],

        "realRecall": [
            "realRecall",
        ],

        "f1": [
            "f1",
        ],

        "auroc": [
            "auroc",
        ],
    }

    drops = {}

    for outputName, candidateNames in metricDefinitions.items():
        sourceValue = getMetric(
            inDomainMetrics,
            candidateNames,
            default=None,
        )

        targetValue = getMetric(
            crossGeneratorMetrics,
            candidateNames,
            default=None,
        )

        if (
            sourceValue is None
            or targetValue is None
        ):
            drops[
                f"{outputName}Drop"
            ] = None

        else:
            drops[
                f"{outputName}Drop"
            ] = float(
                sourceValue
            ) - float(
                targetValue
            )

    return drops


def saveCsv(
    rows,
    outputPath,
    fieldNames,
):
    """
    Save dictionaries to a CSV file.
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
            fieldnames=fieldNames,
            extrasaction="ignore",
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(
                {
                    fieldName: row.get(
                        fieldName,
                        "",
                    )
                    for fieldName in fieldNames
                }
            )

    return outputPath


def printEvaluationResult(
    title,
    summaryRow,
):
    """
    Print one evaluation result.
    """

    print("\n" + "-" * 88)
    print(title)
    print("-" * 88)

    print(
        f"Train generator           : "
        f"{summaryRow['trainGenerator']}"
    )

    print(
        f"Test generator            : "
        f"{summaryRow['testGenerator']}"
    )

    print(
        f"Evaluation type           : "
        f"{summaryRow['evaluationType']}"
    )

    print(
        f"Test samples              : "
        f"{summaryRow['sampleCount']}"
    )

    print(
        f"Real images               : "
        f"{summaryRow['realCount']}"
    )

    print(
        f"Fake images               : "
        f"{summaryRow['fakeCount']}"
    )

    print(
        f"Accuracy                  : "
        f"{float(summaryRow['accuracy']):.4f}"
    )

    print(
        f"Balanced accuracy         : "
        f"{float(summaryRow['balancedAccuracy']):.4f}"
    )

    print(
        f"Precision                 : "
        f"{float(summaryRow['precision']):.4f}"
    )

    print(
        f"Fake recall               : "
        f"{float(summaryRow['fakeRecall']):.4f}"
    )

    print(
        f"Real recall               : "
        f"{float(summaryRow['realRecall']):.4f}"
    )

    print(
        f"F1                        : "
        f"{float(summaryRow['f1']):.4f}"
    )

    print(
        f"AUROC                     : "
        f"{float(summaryRow['auroc']):.4f}"
    )


def printGeneralizationDrops(
    drops,
):
    """
    Print source-performance minus target-performance differences.
    """

    print("\n" + "=" * 88)
    print("GENERALIZATION PERFORMANCE DROP")
    print("=" * 88)

    print(
        "Positive values mean cross-generator performance became worse."
    )

    for metricName, value in drops.items():
        if value is None:
            print(
                f"{metricName:<28}: n/a"
            )

        else:
            print(
                f"{metricName:<28}: "
                f"{value:+.4f}"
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

    device = getDevice()

    checkpoint = readCheckpoint(
        checkpointPath=checkpointPath,
        device=device,
    )

    metadata = checkpoint.get(
        "metadata",
        {},
    )

    sourceGenerator = str(
        getMetadataValue(
            metadata,
            [
                "resolvedFakeFolder",
                "fakeFolder",
            ],
        )
    )

    targetGenerator = (
        args.targetGenerator.strip()
    )

    if (
        sourceGenerator.lower()
        == targetGenerator.lower()
    ):
        raise ValueError(
            "Source and target generators are identical. "
            "Stage 9 requires an unseen target generator.\n"
            f"Source: {sourceGenerator}\n"
            f"Target: {targetGenerator}"
        )

    seed = int(
        getMetadataValue(
            metadata,
            ["seed"],
        )
    )

    balanced = parseBoolean(
        getMetadataValue(
            metadata,
            ["balanced"],
        )
    )

    pretrainedDuringTraining = parseBoolean(
        getMetadataValue(
            metadata,
            ["pretrained"],
            required=False,
            default=True,
        )
    )

    batchSize = (
        args.batchSize
        if args.batchSize is not None
        else int(
            getMetadataValue(
                metadata,
                ["batchSize"],
                required=False,
                default=32,
            )
        )
    )

    workers = (
        args.workers
        if args.workers is not None
        else int(
            getMetadataValue(
                metadata,
                ["workers"],
                required=False,
                default=4,
            )
        )
    )

    rootPath = (
        Path(
            args.root
        ).resolve()
        if args.root is not None
        else findProjectRoot()
    )

    if args.outputDir is not None:
        outputDirectory = Path(
            args.outputDir
        ).resolve()

    else:
        outputDirectory = (
            experimentPath
            / "cross_generator"
            / sanitizeName(
                targetGenerator
            )
        )

    outputDirectory.mkdir(
        parents=True,
        exist_ok=True,
    )

    setSeed(
        seed
    )

    pinMemory = (
        device.type == "cuda"
    )

    print("\n" + "=" * 88)
    print("STAGE 9 — CROSS-GENERATOR GENERALIZATION")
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
        f"Source generator          : "
        f"{sourceGenerator}"
    )

    print(
        f"Target generator          : "
        f"{targetGenerator}"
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
        f"Output directory          : "
        f"{outputDirectory}"
    )

    print("=" * 88)

    # ------------------------------------------------------------------
    # Reconstruct the exact source-generator dataset configuration.
    # ------------------------------------------------------------------

    print(
        "\nReconstructing source-generator dataset..."
    )

    (
        sourceSamplesBySplit,
        sourceCountsBySplit,
        sourceDatasetInfo,
    ) = buildSamples(
        rootPath=rootPath,
        fakeFolderName=sourceGenerator,
        balanced=balanced,
        seed=seed,
    )

    validateSamples(
        samplesBySplit=sourceSamplesBySplit,
        countsBySplit=sourceCountsBySplit,
        fakeFolderName=sourceGenerator,
        fakePath=sourceDatasetInfo["fakePath"],
        allowMetadataFallback=args.allowMetadataFallback,
    )

    validateNoCrossSplitLeakage(
        sourceSamplesBySplit
    )

    # ------------------------------------------------------------------
    # Reconstruct the unseen target-generator dataset.
    # ------------------------------------------------------------------

    print(
        "\nReconstructing target-generator dataset..."
    )

    (
        targetSamplesBySplit,
        targetCountsBySplit,
        targetDatasetInfo,
    ) = buildSamples(
        rootPath=rootPath,
        fakeFolderName=targetGenerator,
        balanced=balanced,
        seed=seed,
    )

    validateSamples(
        samplesBySplit=targetSamplesBySplit,
        countsBySplit=targetCountsBySplit,
        fakeFolderName=targetGenerator,
        fakePath=targetDatasetInfo["fakePath"],
        allowMetadataFallback=args.allowMetadataFallback,
    )

    validateNoCrossSplitLeakage(
        targetSamplesBySplit
    )

    # ------------------------------------------------------------------
    # Additional cross-generator leakage check.
    # ------------------------------------------------------------------

    validateCrossGeneratorLeakage(
        sourceSamplesBySplit=sourceSamplesBySplit,
        targetSamplesBySplit=targetSamplesBySplit,
    )

    sourceTestSamples = sourceSamplesBySplit[
        "testing"
    ]

    targetTestSamples = targetSamplesBySplit[
        "testing"
    ]

    if not sourceTestSamples:
        raise RuntimeError(
            "Source testing split contains zero samples."
        )

    if not targetTestSamples:
        raise RuntimeError(
            "Target testing split contains zero samples."
        )

    overlapSummary = buildOverlapSummary(
        sourceTestSamples=sourceTestSamples,
        targetTestSamples=targetTestSamples,
    )

    print("\n" + "=" * 88)
    print("SOURCE / TARGET TEST OVERLAP")
    print("=" * 88)

    for fieldName, value in overlapSummary.items():
        print(
            f"{fieldName:<35}: "
            f"{value}"
        )

    print("=" * 88)

    # ------------------------------------------------------------------
    # Build the model and load the source-generator checkpoint.
    # ------------------------------------------------------------------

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
        f"\nLoaded checkpoint epoch   : "
        f"{loadedCheckpoint['epoch']}"
    )

    if "bestValAuroc" in loadedCheckpoint:
        print(
            f"Best validation AUROC     : "
            f"{loadedCheckpoint['bestValAuroc']:.4f}"
        )

    # ------------------------------------------------------------------
    # In-domain evaluation:
    #
    #     source generator -> source generator
    # ------------------------------------------------------------------

    print(
        "\nEvaluating in-domain source test set..."
    )

    (
        sourceTestDataset,
        sourceTestLoader,
    ) = buildEvaluationLoader(
        testSamples=sourceTestSamples,
        batchSize=batchSize,
        workers=workers,
        seed=seed,
        pinMemory=pinMemory,
    )

    (
        inDomainMetrics,
        inDomainPredictions,
    ) = evaluateModelWithPredictions(
        model=model,
        loader=sourceTestLoader,
        criterion=criterion,
        device=device,
    )

    if (
        len(inDomainPredictions)
        != len(sourceTestDataset)
    ):
        raise RuntimeError(
            "In-domain prediction count does not match "
            "source testing dataset size."
        )

    inDomainSummary = buildSummaryRow(
        trainGenerator=sourceGenerator,
        testGenerator=sourceGenerator,
        evaluationType="in-domain",
        metrics=inDomainMetrics,
        predictionRecords=inDomainPredictions,
    )

    # ------------------------------------------------------------------
    # Cross-generator evaluation:
    #
    #     source generator -> unseen target generator
    # ------------------------------------------------------------------

    print(
        "\nEvaluating unseen target-generator test set..."
    )

    (
        targetTestDataset,
        targetTestLoader,
    ) = buildEvaluationLoader(
        testSamples=targetTestSamples,
        batchSize=batchSize,
        workers=workers,
        seed=seed,
        pinMemory=pinMemory,
    )

    (
        crossGeneratorMetrics,
        crossGeneratorPredictions,
    ) = evaluateModelWithPredictions(
        model=model,
        loader=targetTestLoader,
        criterion=criterion,
        device=device,
    )

    if (
        len(crossGeneratorPredictions)
        != len(targetTestDataset)
    ):
        raise RuntimeError(
            "Cross-generator prediction count does not match "
            "target testing dataset size."
        )

    crossGeneratorSummary = buildSummaryRow(
        trainGenerator=sourceGenerator,
        testGenerator=targetGenerator,
        evaluationType="cross-generator",
        metrics=crossGeneratorMetrics,
        predictionRecords=crossGeneratorPredictions,
    )

    # ------------------------------------------------------------------
    # Calculate the generalization drop.
    # ------------------------------------------------------------------

    generalizationDrops = buildGeneralizationDrops(
        inDomainMetrics=inDomainMetrics,
        crossGeneratorMetrics=crossGeneratorMetrics,
    )

    # ------------------------------------------------------------------
    # Enrich prediction records.
    # ------------------------------------------------------------------

    enrichedInDomainPredictions = enrichPredictions(
        predictionRecords=inDomainPredictions,
        trainGenerator=sourceGenerator,
        testGenerator=sourceGenerator,
        evaluationType="in-domain",
    )

    enrichedCrossGeneratorPredictions = enrichPredictions(
        predictionRecords=crossGeneratorPredictions,
        trainGenerator=sourceGenerator,
        testGenerator=targetGenerator,
        evaluationType="cross-generator",
    )

    allPredictionRecords = (
        enrichedInDomainPredictions
        + enrichedCrossGeneratorPredictions
    )

    summaryRows = [
        inDomainSummary,
        crossGeneratorSummary,
    ]

    # ------------------------------------------------------------------
    # Save outputs.
    # ------------------------------------------------------------------

    metricsOutputPath = (
        outputDirectory
        / "crossGeneratorMetrics.json"
    )

    summaryOutputPath = (
        outputDirectory
        / "crossGeneratorSummary.csv"
    )

    predictionsOutputPath = (
        outputDirectory
        / "crossGeneratorPredictions.csv"
    )

    metricsPayload = {
        "checkpoint": str(
            checkpointPath
        ),

        "sourceGenerator": sourceGenerator,

        "targetGenerator": targetGenerator,

        "seed": seed,

        "balanced": balanced,

        "batchSize": batchSize,

        "workers": workers,

        "pretrainedDuringTraining": pretrainedDuringTraining,

        "sourceTestSampleCount": len(
            sourceTestSamples
        ),

        "targetTestSampleCount": len(
            targetTestSamples
        ),

        "testOverlapSummary": overlapSummary,

        "inDomainMetrics": inDomainMetrics,

        "crossGeneratorMetrics": crossGeneratorMetrics,

        "generalizationDrops": generalizationDrops,
    }

    saveJson(
        data=metricsPayload,
        outputPath=metricsOutputPath,
    )

    savedSummaryPath = saveCsv(
        rows=summaryRows,
        outputPath=summaryOutputPath,
        fieldNames=SUMMARY_FIELDS,
    )

    savedPredictionsPath = saveCsv(
        rows=allPredictionRecords,
        outputPath=predictionsOutputPath,
        fieldNames=PREDICTION_FIELDS,
    )

    # ------------------------------------------------------------------
    # Print final results.
    # ------------------------------------------------------------------

    printEvaluationResult(
        title="IN-DOMAIN TEST PERFORMANCE",
        summaryRow=inDomainSummary,
    )

    printEvaluationResult(
        title="CROSS-GENERATOR TEST PERFORMANCE",
        summaryRow=crossGeneratorSummary,
    )

    printGeneralizationDrops(
        generalizationDrops
    )

    print("\n" + "=" * 88)
    print("STAGE 9 OUTPUT FILES")
    print("=" * 88)

    print(
        f"Cross-generator metrics   : "
        f"{metricsOutputPath}"
    )

    print(
        f"Cross-generator summary   : "
        f"{savedSummaryPath}"
    )

    print(
        f"Cross-generator predictions: "
        f"{savedPredictionsPath}"
    )

    print("=" * 88)

    print(
        "\nStage 9 completed successfully."
    )


if __name__ == "__main__":
    main()