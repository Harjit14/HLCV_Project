from pathlib import Path
import argparse

from torch import nn

from src.baseline.data import prepareBaselineData
from src.baseline.engine import evaluateModelWithPredictions
from src.baseline.metrics import printMetrics
from src.baseline.model import buildResNet18
from src.baseline.predictions import (
    printPredictionSummary,
    savePredictionsCsv,
)

from src.util import (
    getDevice,
    loadCheckpoint,
    readCheckpoint,
    saveJson,
    setSeed,
)


def parseArguments():
    """
    Parse command-line arguments for final baseline evaluation.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Stage 4: Final evaluation of the clean ResNet-18 "
            "TGIF baseline with per-image prediction saving."
        )
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the saved bestModel.pth checkpoint.",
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
        "--batchSize",
        type=int,
        default=None,
        help=(
            "Override the batch size stored in the checkpoint. "
            "By default, the checkpoint batch size is used."
        ),
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=(
            "Override the DataLoader worker count stored in the checkpoint."
        ),
    )

    parser.add_argument(
        "--allowMetadataFallback",
        action="store_true",
        help=(
            "Allow fallback source/mask matches. "
            "By default, fallback metadata matching causes validation to fail."
        ),
    )

    return parser.parse_args()


def validateArguments(args):
    """
    Validate command-line arguments that can be checked before
    loading the checkpoint.
    """

    checkpointPath = Path(args.checkpoint)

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


def main():
    args = parseArguments()

    validateArguments(args)

    device = getDevice()

    checkpointPath = Path(
        args.checkpoint
    ).resolve()

    # ------------------------------------------------------------------
    # Read checkpoint metadata before constructing the model and dataset.
    # ------------------------------------------------------------------

    checkpoint = readCheckpoint(
        checkpointPath=checkpointPath,
        device=device,
    )

    metadata = checkpoint.get(
        "metadata",
        {},
    )

    if not metadata:
        raise ValueError(
            "Checkpoint does not contain training metadata."
        )

    requiredFields = [
        "resolvedFakeFolder",
        "seed",
        "balanced",
        "pretrained",
    ]

    missingFields = [
        field
        for field in requiredFields
        if field not in metadata
    ]

    if missingFields:
        raise ValueError(
            "Checkpoint metadata is missing required fields: "
            + ", ".join(missingFields)
        )

    # ------------------------------------------------------------------
    # Recover experiment configuration from the checkpoint.
    # ------------------------------------------------------------------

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

    if batchSize <= 0:
        raise ValueError(
            "Batch size must be greater than zero."
        )

    if workers < 0:
        raise ValueError(
            "Workers must be zero or greater."
        )

    setSeed(seed)

    pinMemory = (
        device.type == "cuda"
    )

    # ------------------------------------------------------------------
    # Prepare the test dataset with metadata enabled.
    #
    # This is the key Stage 4 change:
    #
    # testing loader returns:
    #     images, labels, metadata
    #
    # instead of:
    #     images, labels
    # ------------------------------------------------------------------

    data = prepareBaselineData(
        root=args.root,
        fakeFolder=fakeFolder,
        batchSize=batchSize,
        workers=workers,
        seed=seed,
        balanced=balanced,
        pinMemory=pinMemory,
        allowMetadataFallback=args.allowMetadataFallback,
        printSummary=True,
        returnTestMetadata=True,
    )

    testDataset = (
        data["datasetsBySplit"]["testing"]
    )

    testLoader = (
        data["loadersBySplit"]["testing"]
    )

    # ------------------------------------------------------------------
    # Build the architecture.
    #
    # We do not need to download ImageNet weights during evaluation,
    # because every model parameter will immediately be replaced by the
    # saved checkpoint parameters.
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

    # ------------------------------------------------------------------
    # Print evaluation configuration.
    # ------------------------------------------------------------------

    print("\n" + "=" * 88)
    print("STAGE 4 — FINAL RESNET-18 BASELINE EVALUATION")
    print("=" * 88)

    print(
        f"Checkpoint                : "
        f"{checkpointPath}"
    )

    print(
        f"Checkpoint epoch          : "
        f"{loadedCheckpoint['epoch']}"
    )

    print(
        f"Best validation AUROC     : "
        f"{loadedCheckpoint['bestValAuroc']:.4f}"
    )

    print(
        f"Device                    : "
        f"{device}"
    )

    print(
        f"Fake dataset              : "
        f"{fakeFolder}"
    )

    print(
        f"ImageNet pretrained train : "
        f"{pretrainedDuringTraining}"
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
        f"Test samples              : "
        f"{len(testDataset)}"
    )

    print(
        f"Test batches              : "
        f"{len(testLoader)}"
    )

    print("=" * 88 + "\n")

    # ------------------------------------------------------------------
    # Stage 4 detailed evaluation.
    #
    # Returns:
    #     1. Aggregate metrics.
    #     2. One prediction record for every test image.
    # ------------------------------------------------------------------

    (
        testMetrics,
        predictionRecords,
    ) = evaluateModelWithPredictions(
        model=model,
        loader=testLoader,
        criterion=criterion,
        device=device,
    )

    # ------------------------------------------------------------------
    # Safety check: exactly one prediction per test sample.
    # ------------------------------------------------------------------

    if len(predictionRecords) != len(testDataset):
        raise RuntimeError(
            "The number of prediction records does not match the "
            "number of test samples: "
            f"predictions={len(predictionRecords)}, "
            f"testSamples={len(testDataset)}."
        )

    # ------------------------------------------------------------------
    # Print final metrics.
    # ------------------------------------------------------------------

    print("\n" + "=" * 88)
    print("FINAL TEST RESULTS")
    print("=" * 88)

    printMetrics(
        "Test",
        testMetrics,
    )

    print(
        "\nConfusion matrix:"
    )

    print(
        f"  True negatives          : "
        f"{testMetrics['trueNegative']}"
    )

    print(
        f"  False positives         : "
        f"{testMetrics['falsePositive']}"
    )

    print(
        f"  False negatives         : "
        f"{testMetrics['falseNegative']}"
    )

    print(
        f"  True positives          : "
        f"{testMetrics['truePositive']}"
    )

    print("=" * 88)

    # ------------------------------------------------------------------
    # Print compact prediction-record summary.
    # ------------------------------------------------------------------

    printPredictionSummary(
        predictionRecords
    )

    # ------------------------------------------------------------------
    # Define output paths.
    #
    # Everything is saved beside bestModel.pth.
    # ------------------------------------------------------------------

    experimentPath = (
        checkpointPath.parent
    )

    metricsPath = (
        experimentPath
        / "testMetrics.json"
    )

    predictionsPath = (
        experimentPath
        / "predictions.csv"
    )

    # ------------------------------------------------------------------
    # Save overall test metrics.
    # ------------------------------------------------------------------

    resultToSave = {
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
            testDataset
        ),

        "predictionRecordCount": len(
            predictionRecords
        ),

        "testMetrics": testMetrics,
    }

    saveJson(
        data=resultToSave,
        outputPath=metricsPath,
    )

    # ------------------------------------------------------------------
    # Save one row per evaluated image.
    # ------------------------------------------------------------------

    savedPredictionsPath = savePredictionsCsv(
        predictionRecords=predictionRecords,
        outputPath=predictionsPath,
    )

    # ------------------------------------------------------------------
    # Final output summary.
    # ------------------------------------------------------------------

    print("\n" + "=" * 88)
    print("STAGE 4 OUTPUT FILES")
    print("=" * 88)

    print(
        f"Test metrics              : "
        f"{metricsPath}"
    )

    print(
        f"Per-image predictions     : "
        f"{savedPredictionsPath}"
    )

    print(
        f"Prediction rows           : "
        f"{len(predictionRecords)}"
    )

    print("=" * 88)

    print(
        "\nStage 4 completed successfully: "
        "one prediction record was saved for every test image."
    )


if __name__ == "__main__":
    main()