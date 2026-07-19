from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.local_detector.data import (
    buildLocalDetectorLoaders,
    prepareLocalDetectorSamples,
    printDatasetSummary,
    validateLoaderBatch,
)

from src.local_detector.engine import (
    evaluateOneEpoch,
    printEpochMetrics,
    trainOneEpoch,
)

from src.local_detector.losses import (
    PatchAwareLoss,
    printLossConfiguration,
)

from src.local_detector.model import (
    PatchAwareVitDetector,
    buildOptimizerParameterGroups,
    countParameters,
    printModelSummary,
    smokeTestModel,
)

from src.local_detector.transforms import (
    buildEvaluationTransform,
    buildTrainingTransform,
)


def parseArguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a patch-aware DINO/MAE detector for "
            "real-vs-inpainted image classification."
        )
    )

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------

    parser.add_argument(
        "--root",
        type=str,
        default=None,
        help=(
            "Dataset root containing orig, masks and fake folders. "
            "When omitted, the code searches automatically."
        ),
    )

    parser.add_argument(
        "--fakeFolder",
        type=str,
        default="ps-sp",
        choices=[
            "ps-sp",
            "sd2-fr",
            "sd2-sp",
            "sdxl-fr",
        ],
        help="Fake-image pipeline used for training.",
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
        "--unbalanced",
        action="store_true",
        help=(
            "Disable balanced real/fake sampling. Balanced sampling is "
            "enabled by default."
        ),
    )

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------

    parser.add_argument(
        "--backbone",
        type=str,
        default="dino",
        choices=[
            "dino",
            "mae",
        ],
        help="Pretrained ViT backbone.",
    )

    parser.add_argument(
        "--inputSize",
        type=int,
        default=224,
        help=(
            "Square model input size. Start with 224. Larger values "
            "require substantially more GPU memory."
        ),
    )

    parser.add_argument(
        "--hiddenDimension",
        type=int,
        default=256,
        help="Hidden dimension of the image and patch heads.",
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.3,
        help="Dropout probability in the classification heads.",
    )

    parser.add_argument(
        "--attentionTemperature",
        type=float,
        default=0.15,
        help=(
            "Softmax temperature for suspicious-patch attention. "
            "Smaller values produce more concentrated attention."
        ),
    )

    parser.add_argument(
        "--topKFraction",
        type=float,
        default=0.05,
        help=(
            "Fraction of the most suspicious patches used for the "
            "top-k image-level summary."
        ),
    )

    parser.add_argument(
        "--unfreezeLastBlocks",
        type=int,
        default=0,
        help=(
            "Number of final transformer blocks to fine-tune. "
            "Use 0 for the first frozen-backbone experiment."
        ),
    )

    parser.add_argument(
        "--noPretrained",
        action="store_true",
        help=(
            "Do not load pretrained DINO/MAE weights. This is mainly "
            "for debugging and is not recommended for the experiment."
        ),
    )

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    parser.add_argument(
        "--patchLossWeight",
        type=float,
        default=0.5,
        help="Weight of patch-level binary cross-entropy.",
    )

    parser.add_argument(
        "--diceLossWeight",
        type=float,
        default=0.2,
        help="Weight of patch-level Dice loss.",
    )

    parser.add_argument(
        "--attentionLossWeight",
        type=float,
        default=0.2,
        help="Weight of attention-inside-mask guidance.",
    )

    parser.add_argument(
        "--positivePatchWeight",
        type=float,
        default=5.0,
        help=(
            "Additional loss weight applied to manipulated patches."
        ),
    )

    parser.add_argument(
        "--attentionTargetThreshold",
        type=float,
        default=0.01,
        help=(
            "Minimum manipulated fraction for a patch to count as part "
            "of the attention target."
        ),
    )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Maximum number of training epochs.",
    )

    parser.add_argument(
        "--batchSize",
        type=int,
        default=16,
        help="Image batch size.",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help=(
            "DataLoader worker count. On Windows, use 0 first if "
            "multiprocessing causes problems."
        ),
    )

    parser.add_argument(
        "--headLearningRate",
        type=float,
        default=3e-4,
        help="Learning rate for the patch and image heads.",
    )

    parser.add_argument(
        "--backboneLearningRate",
        type=float,
        default=1e-5,
        help=(
            "Learning rate for the unfrozen transformer blocks. "
            "Ignored when the complete backbone is frozen."
        ),
    )

    parser.add_argument(
        "--weightDecay",
        type=float,
        default=1e-4,
        help="AdamW weight decay.",
    )

    parser.add_argument(
        "--gradientClip",
        type=float,
        default=1.0,
        help=(
            "Maximum gradient norm. Use 0 to disable gradient clipping."
        ),
    )

    parser.add_argument(
        "--scheduler",
        type=str,
        default="cosine",
        choices=[
            "cosine",
            "none",
        ],
        help="Learning-rate scheduler.",
    )

    parser.add_argument(
        "--earlyStoppingPatience",
        type=int,
        default=5,
        help=(
            "Stop after this many epochs without validation improvement. "
            "Use 0 to disable early stopping."
        ),
    )

    parser.add_argument(
        "--minimumImprovement",
        type=float,
        default=1e-4,
        help=(
            "Minimum validation-score increase required to count as an "
            "improvement."
        ),
    )

    parser.add_argument(
        "--horizontalFlipProbability",
        type=float,
        default=0.5,
        help="Training probability for aligned image-mask flipping.",
    )

    parser.add_argument(
        "--mildColorJitter",
        type=float,
        default=0.0,
        help=(
            "Training colour-jitter magnitude. Keep at zero initially "
            "to avoid destroying weak forensic signals."
        ),
    )

    parser.add_argument(
        "--disableAmp",
        action="store_true",
        help="Disable CUDA automatic mixed precision.",
    )

    parser.add_argument(
        "--printEvery",
        type=int,
        default=0,
        help=(
            "Print batch-level losses every N batches. "
            "Use 0 to disable batch-level printing."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )

    # ------------------------------------------------------------------
    # Checkpointing and outputs
    # ------------------------------------------------------------------

    parser.add_argument(
        "--outputRoot",
        type=str,
        default="outputs/local_detector",
        help="Root directory for local-detector experiments.",
    )

    parser.add_argument(
        "--runName",
        type=str,
        default=None,
        help=(
            "Optional explicit experiment-directory name. A descriptive "
            "name is generated automatically when omitted."
        ),
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help=(
            "Resume the exact training run from a checkpoint, including "
            "optimizer and scheduler state."
        ),
    )

    parser.add_argument(
        "--initializeFrom",
        type=str,
        default=None,
        help=(
            "Load only model weights from another checkpoint. Use this "
            "to initialize partial fine-tuning from the best frozen model."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Delete an existing output directory before starting a fresh "
            "run."
        ),
    )

    return parser.parse_args()


def validateArguments(
    arguments: argparse.Namespace,
) -> None:
    if arguments.epochs <= 0:
        raise ValueError(
            "epochs must be greater than zero."
        )

    if arguments.batchSize <= 0:
        raise ValueError(
            "batchSize must be greater than zero."
        )

    if arguments.workers < 0:
        raise ValueError(
            "workers cannot be negative."
        )

    if arguments.headLearningRate <= 0:
        raise ValueError(
            "headLearningRate must be positive."
        )

    if arguments.backboneLearningRate <= 0:
        raise ValueError(
            "backboneLearningRate must be positive."
        )

    if arguments.weightDecay < 0:
        raise ValueError(
            "weightDecay cannot be negative."
        )

    if arguments.earlyStoppingPatience < 0:
        raise ValueError(
            "earlyStoppingPatience cannot be negative."
        )

    if arguments.minimumImprovement < 0:
        raise ValueError(
            "minimumImprovement cannot be negative."
        )

    if arguments.resume and arguments.initializeFrom:
        raise ValueError(
            "--resume and --initializeFrom cannot be used together."
        )


def setRandomSeed(
    seed: int,
) -> None:
    random.seed(
        seed
    )

    np.random.seed(
        seed
    )

    torch.manual_seed(
        seed
    )

    if torch.cuda.is_available():
        torch.cuda.manual_seed(
            seed
        )

        torch.cuda.manual_seed_all(
            seed
        )

    # Determinism is useful when comparing DINO, MAE and ResNet.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def makeJsonSafe(
    value,
):
    if isinstance(
        value,
        Path,
    ):
        return str(
            value
        )

    if isinstance(
        value,
        torch.device,
    ):
        return str(
            value
        )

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
            str(key): makeJsonSafe(
                item
            )
            for key, item in value.items()
        }

    if isinstance(
        value,
        (list, tuple, set),
    ):
        return [
            makeJsonSafe(
                item
            )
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

    return str(
        value
    )


def saveJson(
    data,
    outputPath: str | Path,
) -> Path:
    outputPath = Path(
        outputPath
    )

    outputPath.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with outputPath.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            makeJsonSafe(
                data
            ),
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
    )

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
        # Compatibility with older PyTorch releases.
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

    if "modelStateDict" not in checkpoint:
        raise KeyError(
            "Checkpoint is missing modelStateDict."
        )

    return checkpoint


def createGradScaler(
    enabled: bool,
):
    try:
        return torch.amp.GradScaler(
            "cuda",
            enabled=enabled,
        )

    except (
        AttributeError,
        TypeError,
    ):
        return torch.cuda.amp.GradScaler(
            enabled=enabled,
        )


def buildRunName(
    arguments: argparse.Namespace,
) -> str:
    if arguments.runName:
        return arguments.runName

    trainingMode = (
        "frozen"
        if arguments.unfreezeLastBlocks == 0
        else (
            f"unfreeze"
            f"{arguments.unfreezeLastBlocks}"
        )
    )

    return (
        f"{arguments.backbone}_"
        f"patchaware_"
        f"{arguments.fakeFolder}_"
        f"{arguments.inputSize}_"
        f"{trainingMode}_"
        f"seed{arguments.seed}"
    )


def prepareOutputDirectory(
    arguments: argparse.Namespace,
) -> Path:
    outputRoot = Path(
        arguments.outputRoot
    )

    outputDirectory = (
        outputRoot
        / arguments.fakeFolder
        / buildRunName(
            arguments
        )
    )

    # Resume writes back into the checkpoint's experiment directory.
    if arguments.resume:
        checkpointPath = Path(
            arguments.resume
        ).resolve()

        outputDirectory = (
            checkpointPath.parent
        )

        outputDirectory.mkdir(
            parents=True,
            exist_ok=True,
        )

        return outputDirectory

    if outputDirectory.exists():
        if arguments.overwrite:
            shutil.rmtree(
                outputDirectory
            )

        else:
            existingFiles = list(
                outputDirectory.iterdir()
            )

            if existingFiles:
                raise FileExistsError(
                    "Output directory already exists and is not empty:\n"
                    f"{outputDirectory}\n\n"
                    "Use --overwrite, --resume, or a different --runName."
                )

    outputDirectory.mkdir(
        parents=True,
        exist_ok=True,
    )

    return outputDirectory


def buildModelConfiguration(
    arguments: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "backboneName": arguments.backbone,
        "inputSize": arguments.inputSize,
        "numClasses": 2,
        "hiddenDimension": arguments.hiddenDimension,
        "dropout": arguments.dropout,
        "attentionTemperature": (
            arguments.attentionTemperature
        ),
        "topKFraction": arguments.topKFraction,
        "unfreezeLastBlocks": (
            arguments.unfreezeLastBlocks
        ),
    }


def buildLossConfiguration(
    arguments: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "patchLossWeight": (
            arguments.patchLossWeight
        ),
        "diceLossWeight": (
            arguments.diceLossWeight
        ),
        "attentionLossWeight": (
            arguments.attentionLossWeight
        ),
        "positivePatchWeight": (
            arguments.positivePatchWeight
        ),
        "attentionTargetThreshold": (
            arguments.attentionTargetThreshold
        ),
    }


def validateInitializationCheckpoint(
    checkpoint: dict[str, Any],
    arguments: argparse.Namespace,
) -> None:
    checkpointModelConfig = checkpoint.get(
        "modelConfig",
        {},
    )

    checkpointBackbone = checkpointModelConfig.get(
        "backboneName"
    )

    checkpointInputSize = checkpointModelConfig.get(
        "inputSize"
    )

    if (
        checkpointBackbone is not None
        and checkpointBackbone
        != arguments.backbone
    ):
        raise ValueError(
            "Initialization checkpoint uses a different backbone.\n"
            f"Checkpoint: {checkpointBackbone}\n"
            f"Current   : {arguments.backbone}"
        )

    if (
        checkpointInputSize is not None
        and int(
            checkpointInputSize
        )
        != arguments.inputSize
    ):
        raise ValueError(
            "Initialization checkpoint uses a different input size.\n"
            f"Checkpoint: {checkpointInputSize}\n"
            f"Current   : {arguments.inputSize}"
        )


def createScheduler(
    optimizer,
    arguments: argparse.Namespace,
):
    if arguments.scheduler == "none":
        return None

    if arguments.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(
                1,
                arguments.epochs,
            ),
            eta_min=0.0,
        )

    raise ValueError(
        f"Unsupported scheduler: {arguments.scheduler}"
    )


def getLearningRates(
    optimizer,
) -> dict[str, float]:
    learningRates = {}

    for groupIndex, group in enumerate(
        optimizer.param_groups
    ):
        groupName = group.get(
            "groupName",
            f"group{groupIndex}",
        )

        learningRates[
            groupName
        ] = float(
            group["lr"]
        )

    return learningRates


def getSelectionScore(
    validationMetrics: dict[str, Any],
) -> tuple[str, float]:
    """
    Select checkpoints by validation AUROC.

    Balanced accuracy is used only when AUROC cannot be calculated.
    """

    validationAuroc = validationMetrics.get(
        "auroc"
    )

    if validationAuroc is not None:
        return (
            "auroc",
            float(
                validationAuroc
            ),
        )

    return (
        "balancedAccuracy",
        float(
            validationMetrics[
                "balancedAccuracy"
            ]
        ),
    )


def saveCheckpoint(
    outputPath: str | Path,
    epoch: int,
    model,
    optimizer,
    scheduler,
    scaler,
    bestValidationScore: float,
    bestValidationMetricName: str,
    epochsWithoutImprovement: int,
    history: list[dict[str, Any]],
    modelConfig: dict[str, Any],
    lossConfig: dict[str, Any],
    arguments: argparse.Namespace,
    datasetInfo,
    resolvedRoot: Path,
) -> Path:
    outputPath = Path(
        outputPath
    )

    outputPath.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "epoch": int(
            epoch
        ),

        "modelStateDict": (
            model.state_dict()
        ),

        "optimizerStateDict": (
            optimizer.state_dict()
        ),

        "schedulerStateDict": (
            scheduler.state_dict()
            if scheduler is not None
            else None
        ),

        "scalerStateDict": (
            scaler.state_dict()
            if scaler is not None
            else None
        ),

        "bestValidationScore": float(
            bestValidationScore
        ),

        "bestValidationMetricName": (
            bestValidationMetricName
        ),

        "epochsWithoutImprovement": int(
            epochsWithoutImprovement
        ),

        "history": history,

        "modelConfig": modelConfig,

        "lossConfig": lossConfig,

        "trainingArguments": vars(
            arguments
        ),

        "datasetInfo": makeJsonSafe(
            datasetInfo
        ),

        "resolvedDatasetRoot": str(
            resolvedRoot
        ),

        "patchGridSize": list(
            model.patchGridSize
        ),

        "patchCount": int(
            model.patchCount
        ),

        "parameterCounts": countParameters(
            model
        ),
    }

    torch.save(
        checkpoint,
        outputPath,
    )

    return outputPath


def main() -> None:
    arguments = parseArguments()

    validateArguments(
        arguments
    )

    setRandomSeed(
        arguments.seed
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    useAmp = (
        not arguments.disableAmp
        and device.type == "cuda"
    )

    outputDirectory = prepareOutputDirectory(
        arguments
    )

    bestCheckpointPath = (
        outputDirectory
        / "bestModel.pth"
    )

    latestCheckpointPath = (
        outputDirectory
        / "latestModel.pth"
    )

    historyPath = (
        outputDirectory
        / "trainingHistory.json"
    )

    runConfigPath = (
        outputDirectory
        / "runConfig.json"
    )

    print("\n" + "=" * 100)
    print("PATCH-AWARE LOCAL DETECTOR TRAINING")
    print("=" * 100)

    print(
        f"Device                    : {device}"
    )

    print(
        f"Automatic mixed precision : {useAmp}"
    )

    print(
        f"Output directory          : {outputDirectory}"
    )

    print("=" * 100)

    resumeCheckpoint = None
    initializationCheckpoint = None

    if arguments.resume:
        resumeCheckpoint = loadCheckpoint(
            arguments.resume,
            device,
        )

    if arguments.initializeFrom:
        initializationCheckpoint = loadCheckpoint(
            arguments.initializeFrom,
            device,
        )

        validateInitializationCheckpoint(
            initializationCheckpoint,
            arguments,
        )

    # A checkpoint contains the complete backbone state, so pretrained
    # weights do not need to be downloaded again when loading one.
    loadingCheckpoint = (
        resumeCheckpoint is not None
        or initializationCheckpoint is not None
    )

    usePretrainedWeights = (
        not arguments.noPretrained
        and not loadingCheckpoint
    )

    modelConfig = buildModelConfiguration(
        arguments
    )

    model = PatchAwareVitDetector(
        backboneName=modelConfig[
            "backboneName"
        ],

        inputSize=modelConfig[
            "inputSize"
        ],

        numClasses=modelConfig[
            "numClasses"
        ],

        hiddenDimension=modelConfig[
            "hiddenDimension"
        ],

        dropout=modelConfig[
            "dropout"
        ],

        attentionTemperature=modelConfig[
            "attentionTemperature"
        ],

        topKFraction=modelConfig[
            "topKFraction"
        ],

        pretrained=usePretrainedWeights,

        unfreezeLastBlocks=modelConfig[
            "unfreezeLastBlocks"
        ],
    ).to(
        device
    )

    if initializationCheckpoint is not None:
        model.load_state_dict(
            initializationCheckpoint[
                "modelStateDict"
            ],
            strict=True,
        )

        print(
            "\nInitialized model weights from:\n"
            f"{arguments.initializeFrom}"
        )

    if resumeCheckpoint is not None:
        model.load_state_dict(
            resumeCheckpoint[
                "modelStateDict"
            ],
            strict=True,
        )

        print(
            "\nResuming model weights from:\n"
            f"{arguments.resume}"
        )

    printModelSummary(
        model
    )

    smokeTestModel(
        model=model,
        device=device,
        batchSize=2,
    )

    trainingTransform = buildTrainingTransform(
        inputSize=arguments.inputSize,

        horizontalFlipProbability=(
            arguments.horizontalFlipProbability
        ),

        mildColorJitter=(
            arguments.mildColorJitter
        ),
    )

    evaluationTransform = buildEvaluationTransform(
        inputSize=arguments.inputSize,
        corruption="clean",
    )

    (
        samplesBySplit,
        countsBySplit,
        datasetInfo,
        resolvedRoot,
    ) = prepareLocalDetectorSamples(
        fakeFolder=arguments.fakeFolder,

        seed=arguments.seed,

        balanced=(
            not arguments.unbalanced
        ),

        rootPath=arguments.root,

        allowMetadataFallback=(
            arguments.allowMetadataFallback
        ),
    )

    printDatasetSummary(
        samplesBySplit=samplesBySplit,
        patchGridSize=model.patchGridSize,
    )

    (
        datasetsBySplit,
        loadersBySplit,
    ) = buildLocalDetectorLoaders(
        samplesBySplit=samplesBySplit,

        trainingTransform=trainingTransform,

        evaluationTransform=evaluationTransform,

        patchGridSize=model.patchGridSize,

        batchSize=arguments.batchSize,

        workers=arguments.workers,

        seed=arguments.seed,
    )

    validateLoaderBatch(
        loader=loadersBySplit[
            "training"
        ],

        expectedPatchCount=(
            model.patchCount
        ),
    )

    lossConfig = buildLossConfiguration(
        arguments
    )

    lossFunction = PatchAwareLoss(
        patchLossWeight=lossConfig[
            "patchLossWeight"
        ],

        diceLossWeight=lossConfig[
            "diceLossWeight"
        ],

        attentionLossWeight=lossConfig[
            "attentionLossWeight"
        ],

        positivePatchWeight=lossConfig[
            "positivePatchWeight"
        ],

        attentionTargetThreshold=lossConfig[
            "attentionTargetThreshold"
        ],
    )

    printLossConfiguration(
        lossFunction
    )

    optimizerParameterGroups = (
        buildOptimizerParameterGroups(
            model=model,

            headLearningRate=(
                arguments.headLearningRate
            ),

            backboneLearningRate=(
                arguments.backboneLearningRate
            ),
        )
    )

    optimizer = torch.optim.AdamW(
        optimizerParameterGroups,

        weight_decay=(
            arguments.weightDecay
        ),
    )

    scheduler = createScheduler(
        optimizer,
        arguments,
    )

    scaler = createGradScaler(
        enabled=useAmp
    )

    startEpoch = 1

    bestValidationScore = float(
        "-inf"
    )

    bestValidationMetricName = (
        "auroc"
    )

    epochsWithoutImprovement = 0

    history = []

    if resumeCheckpoint is not None:
        if "optimizerStateDict" in resumeCheckpoint:
            optimizer.load_state_dict(
                resumeCheckpoint[
                    "optimizerStateDict"
                ]
            )

        if (
            scheduler is not None
            and resumeCheckpoint.get(
                "schedulerStateDict"
            )
            is not None
        ):
            scheduler.load_state_dict(
                resumeCheckpoint[
                    "schedulerStateDict"
                ]
            )

        if (
            scaler is not None
            and resumeCheckpoint.get(
                "scalerStateDict"
            )
            is not None
        ):
            scaler.load_state_dict(
                resumeCheckpoint[
                    "scalerStateDict"
                ]
            )

        startEpoch = int(
            resumeCheckpoint.get(
                "epoch",
                0,
            )
        ) + 1

        bestValidationScore = float(
            resumeCheckpoint.get(
                "bestValidationScore",
                float("-inf"),
            )
        )

        bestValidationMetricName = (
            resumeCheckpoint.get(
                "bestValidationMetricName",
                "auroc",
            )
        )

        epochsWithoutImprovement = int(
            resumeCheckpoint.get(
                "epochsWithoutImprovement",
                0,
            )
        )

        history = list(
            resumeCheckpoint.get(
                "history",
                [],
            )
        )

        print(
            f"\nResuming from epoch {startEpoch}."
        )

    runConfiguration = {
        "arguments": vars(
            arguments
        ),

        "modelConfig": modelConfig,

        "lossConfig": lossConfig,

        "device": str(
            device
        ),

        "ampEnabled": useAmp,

        "datasetRoot": str(
            resolvedRoot
        ),

        "datasetInfo": makeJsonSafe(
            datasetInfo
        ),

        "countsBySplit": makeJsonSafe(
            countsBySplit
        ),

        "patchGridSize": list(
            model.patchGridSize
        ),

        "patchCount": model.patchCount,

        "parameterCounts": countParameters(
            model
        ),
    }

    saveJson(
        runConfiguration,
        runConfigPath,
    )

    if startEpoch > arguments.epochs:
        raise ValueError(
            "The resumed checkpoint is already beyond the requested "
            "number of epochs.\n"
            f"Start epoch : {startEpoch}\n"
            f"Epoch limit : {arguments.epochs}"
        )

    for epoch in range(
        startEpoch,
        arguments.epochs + 1,
    ):
        learningRatesBeforeEpoch = getLearningRates(
            optimizer
        )

        trainingResult = trainOneEpoch(
            model=model,

            loader=loadersBySplit[
                "training"
            ],

            lossFunction=lossFunction,

            optimizer=optimizer,

            device=device,

            scaler=scaler,

            useAmp=useAmp,

            gradientClip=(
                arguments.gradientClip
                if arguments.gradientClip > 0
                else None
            ),

            printEvery=arguments.printEvery,
        )

        validationResult = evaluateOneEpoch(
            model=model,

            loader=loadersBySplit[
                "validation"
            ],

            lossFunction=lossFunction,

            device=device,

            useAmp=useAmp,

            collectPredictions=False,

            collectPatchMaps=False,
        )

        trainingMetrics = trainingResult[
            "metrics"
        ]

        validationMetrics = validationResult[
            "metrics"
        ]

        printEpochMetrics(
            epoch=epoch,
            trainingMetrics=trainingMetrics,
            validationMetrics=validationMetrics,
        )

        (
            selectionMetricName,
            selectionScore,
        ) = getSelectionScore(
            validationMetrics
        )

        improved = (
            selectionScore
            > bestValidationScore
            + arguments.minimumImprovement
        )

        if improved:
            bestValidationScore = (
                selectionScore
            )

            bestValidationMetricName = (
                selectionMetricName
            )

            epochsWithoutImprovement = 0

        else:
            epochsWithoutImprovement += 1

        historyEntry = {
            "epoch": epoch,

            "learningRates": (
                learningRatesBeforeEpoch
            ),

            "training": (
                trainingMetrics
            ),

            "validation": (
                validationMetrics
            ),

            "selectionMetric": (
                selectionMetricName
            ),

            "selectionScore": (
                selectionScore
            ),

            "improved": (
                improved
            ),

            "bestValidationScore": (
                bestValidationScore
            ),

            "epochsWithoutImprovement": (
                epochsWithoutImprovement
            ),
        }

        history.append(
            historyEntry
        )

        saveJson(
            history,
            historyPath,
        )

        saveCheckpoint(
            outputPath=latestCheckpointPath,

            epoch=epoch,

            model=model,

            optimizer=optimizer,

            scheduler=scheduler,

            scaler=scaler,

            bestValidationScore=(
                bestValidationScore
            ),

            bestValidationMetricName=(
                bestValidationMetricName
            ),

            epochsWithoutImprovement=(
                epochsWithoutImprovement
            ),

            history=history,

            modelConfig=modelConfig,

            lossConfig=lossConfig,

            arguments=arguments,

            datasetInfo=datasetInfo,

            resolvedRoot=resolvedRoot,
        )

        if improved:
            saveCheckpoint(
                outputPath=bestCheckpointPath,

                epoch=epoch,

                model=model,

                optimizer=optimizer,

                scheduler=scheduler,

                scaler=scaler,

                bestValidationScore=(
                    bestValidationScore
                ),

                bestValidationMetricName=(
                    bestValidationMetricName
                ),

                epochsWithoutImprovement=(
                    epochsWithoutImprovement
                ),

                history=history,

                modelConfig=modelConfig,

                lossConfig=lossConfig,

                arguments=arguments,

                datasetInfo=datasetInfo,

                resolvedRoot=resolvedRoot,
            )

            print(
                "\nSaved new best checkpoint:"
            )

            print(
                bestCheckpointPath
            )

            print(
                f"Validation {selectionMetricName}: "
                f"{selectionScore:.4f}"
            )

        if scheduler is not None:
            scheduler.step()

        if (
            arguments.earlyStoppingPatience > 0
            and epochsWithoutImprovement
            >= arguments.earlyStoppingPatience
        ):
            print(
                "\nEarly stopping triggered."
            )

            print(
                "Epochs without improvement: "
                f"{epochsWithoutImprovement}"
            )

            break

    print("\n" + "=" * 100)
    print("TRAINING COMPLETE")
    print("=" * 100)

    print(
        f"Best validation metric    : "
        f"{bestValidationMetricName}"
    )

    print(
        f"Best validation score     : "
        f"{bestValidationScore:.4f}"
    )

    print(
        f"Best checkpoint           : "
        f"{bestCheckpointPath}"
    )

    print(
        f"Latest checkpoint         : "
        f"{latestCheckpointPath}"
    )

    print(
        f"Training history          : "
        f"{historyPath}"
    )

    print("=" * 100)


if __name__ == "__main__":
    main()