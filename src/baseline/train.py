from pathlib import Path
import argparse

import torch
from torch import nn

from src.baseline.data import prepareBaselineData
from src.baseline.engine import (
    evaluateModel,
    trainOneEpoch,
)
from src.baseline.metrics import printMetrics
from src.baseline.model import buildResNet18

from src.util import (
    getDevice,
    sanitizeName,
    saveCheckpoint,
    saveJson,
    setSeed,
)


def parseArguments():
    parser = argparse.ArgumentParser(
        description=(
            "Stage 3: Train the clean ResNet-18 baseline "
            "for TGIF real-vs-inpainted classification."
        )
    )

    parser.add_argument(
        "--root",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--fakeFolder",
        type=str,
        default="sd2-sp",
    )

    parser.add_argument(
        "--batchSize",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--weightDecay",
        type=float,
        default=1e-2,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--outputDir",
        type=str,
        default="outputs/baseline",
    )

    parser.add_argument(
        "--runName",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--fullDataset",
        action="store_true",
    )

    parser.add_argument(
        "--allowMetadataFallback",
        action="store_true",
    )

    parser.add_argument(
        "--noPretrained",
        action="store_true",
        help="Train ResNet-18 without ImageNet pretrained weights.",
    )

    return parser.parse_args()


def validateArguments(args):
    if args.batchSize <= 0:
        raise ValueError(
            "--batchSize must be greater than zero."
        )

    if args.workers < 0:
        raise ValueError(
            "--workers must be zero or greater."
        )

    if args.epochs <= 0:
        raise ValueError(
            "--epochs must be greater than zero."
        )

    if args.lr <= 0:
        raise ValueError(
            "--lr must be greater than zero."
        )

    if args.weightDecay < 0:
        raise ValueError(
            "--weightDecay cannot be negative."
        )


def main():
    args = parseArguments()

    validateArguments(args)

    setSeed(args.seed)

    device = getDevice()

    pinMemory = (
        device.type == "cuda"
    )

    data = prepareBaselineData(
        root=args.root,
        fakeFolder=args.fakeFolder,
        batchSize=args.batchSize,
        workers=args.workers,
        seed=args.seed,
        balanced=not args.fullDataset,
        pinMemory=pinMemory,
        allowMetadataFallback=args.allowMetadataFallback,
        printSummary=True,
    )

    datasetInfo = data["datasetInfo"]
    datasetsBySplit = data["datasetsBySplit"]
    loadersBySplit = data["loadersBySplit"]

    trainDataset = (
        datasetsBySplit["training"]
    )

    valDataset = (
        datasetsBySplit["validation"]
    )

    testDataset = (
        datasetsBySplit["testing"]
    )

    trainLoader = (
        loadersBySplit["training"]
    )

    valLoader = (
        loadersBySplit["validation"]
    )

    testLoader = (
        loadersBySplit["testing"]
    )

    if args.runName is not None:
        experimentName = args.runName
    else:
        experimentName = (
            f"resnet18_"
            f"{datasetInfo['resolvedFakeFolder']}_"
            f"seed{args.seed}"
        )

    experimentName = sanitizeName(
        experimentName
    )

    outputPath = (
        Path(args.outputDir)
        / experimentName
    )

    outputPath.mkdir(
        parents=True,
        exist_ok=True,
    )

    bestModelPath = (
        outputPath / "bestModel.pth"
    )

    trainingHistoryPath = (
        outputPath / "trainingHistory.json"
    )

    runConfigPath = (
        outputPath / "runConfig.json"
    )

    print("\n" + "=" * 88)
    print("STAGE 3 — RESNET-18 BASELINE TRAINING")
    print("=" * 88)

    print(f"Device                    : {device}")

    if device.type == "cuda":
        print(
            f"CUDA GPUs                 : "
            f"{torch.cuda.device_count()}"
        )

    print(
        "Model                     : "
        "ResNet-18"
    )

    print(
        f"Pretrained ImageNet       : "
        f"{not args.noPretrained}"
    )

    print(
        f"Fake dataset              : "
        f"{datasetInfo['resolvedFakeFolder']}"
    )

    print(
        f"Training samples          : "
        f"{len(trainDataset)}"
    )

    print(
        f"Validation samples        : "
        f"{len(valDataset)}"
    )

    print(
        f"Testing samples           : "
        f"{len(testDataset)}"
    )

    print(
        f"Batch size                : "
        f"{args.batchSize}"
    )

    print(
        f"Workers                   : "
        f"{args.workers}"
    )

    print(
        f"Epochs                    : "
        f"{args.epochs}"
    )

    print(
        f"Learning rate             : "
        f"{args.lr}"
    )

    print(
        f"Weight decay              : "
        f"{args.weightDecay}"
    )

    print(
        f"Seed                      : "
        f"{args.seed}"
    )

    print(
        f"Dataset mode              : "
        f"{'full' if args.fullDataset else 'balanced'}"
    )

    print(
        f"Training batches          : "
        f"{len(trainLoader)}"
    )

    print(
        f"Validation batches        : "
        f"{len(valLoader)}"
    )

    print(
        f"Testing batches           : "
        f"{len(testLoader)}"
    )

    print(
        f"Output directory          : "
        f"{outputPath}"
    )

    print("=" * 88 + "\n")

    model = buildResNet18(
        device=device,
        pretrained=not args.noPretrained,
        numClasses=2,
        useDataParallel=True,
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weightDecay,
    )

    runConfig = {
        "modelName": "resnet18",
        "pretrained": not args.noPretrained,
        "numClasses": 2,
        "fakeFolder": args.fakeFolder,
        "resolvedFakeFolder": datasetInfo[
            "resolvedFakeFolder"
        ],
        "seed": args.seed,
        "balanced": not args.fullDataset,
        "batchSize": args.batchSize,
        "workers": args.workers,
        "epochs": args.epochs,
        "learningRate": args.lr,
        "weightDecay": args.weightDecay,
        "outputPath": str(outputPath),
    }

    saveJson(
        data=runConfig,
        outputPath=runConfigPath,
    )

    bestValAuroc = -1.0
    bestEpoch = None

    trainingHistory = []

    for epoch in range(
        1,
        args.epochs + 1,
    ):
        print(
            "\n"
            + "-" * 88
        )

        print(
            f"EPOCH {epoch}/{args.epochs}"
        )

        print(
            "-" * 88
        )

        trainLoss, trainAccuracy = (
            trainOneEpoch(
                model=model,
                loader=trainLoader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
            )
        )

        valMetrics = evaluateModel(
            model=model,
            loader=valLoader,
            criterion=criterion,
            device=device,
        )

        print(
            f"Training   "
            f"loss={trainLoss:.4f} "
            f"acc={trainAccuracy:.4f}"
        )

        printMetrics(
            "Validation",
            valMetrics,
        )

        epochRecord = {
            "epoch": epoch,
            "trainLoss": trainLoss,
            "trainAccuracy": trainAccuracy,
            "valLoss": valMetrics["loss"],
            "valAccuracy": valMetrics["accuracy"],
            "valBalancedAccuracy": valMetrics[
                "balancedAccuracy"
            ],
            "valPrecision": valMetrics["precision"],
            "valRecall": valMetrics["recall"],
            "valRealRecall": valMetrics["realRecall"],
            "valF1": valMetrics["f1"],
            "valAuroc": valMetrics["auroc"],
        }

        trainingHistory.append(
            epochRecord
        )

        saveJson(
            data=trainingHistory,
            outputPath=trainingHistoryPath,
        )

        if (
            valMetrics["auroc"]
            > bestValAuroc
        ):
            bestValAuroc = (
                valMetrics["auroc"]
            )

            bestEpoch = epoch

            checkpointMetadata = {
                **runConfig,
                "bestEpoch": bestEpoch,
                "bestValAuroc": bestValAuroc,
            }

            saveCheckpoint(
                model=model,
                checkpointPath=bestModelPath,
                epoch=epoch,
                bestValAuroc=bestValAuroc,
                metadata=checkpointMetadata,
            )

            print(
                f"Saved new best checkpoint: "
                f"{bestModelPath}"
            )

            print(
                f"Best validation AUROC     : "
                f"{bestValAuroc:.4f}"
            )

    print("\n" + "=" * 88)
    print("TRAINING COMPLETE")
    print("=" * 88)

    print(
        f"Best epoch                : "
        f"{bestEpoch}"
    )

    print(
        f"Best validation AUROC     : "
        f"{bestValAuroc:.4f}"
    )

    print(
        f"Best checkpoint           : "
        f"{bestModelPath}"
    )

    print(
        f"Training history          : "
        f"{trainingHistoryPath}"
    )

    print(
        f"Run configuration         : "
        f"{runConfigPath}"
    )

    print("=" * 88)

    print(
        "\nTraining is complete. "
        "Run the separate evaluation script on the saved best checkpoint."
    )


if __name__ == "__main__":
    main()