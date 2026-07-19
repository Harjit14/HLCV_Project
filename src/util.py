from pathlib import Path
import json
import random
import re

import torch
from torch import nn


def setSeed(seed: int) -> None:
    """
    Set random seeds for reproducibility.
    """

    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def getDevice() -> torch.device:
    """
    Return the best available computation device.

    Priority:
        1. CUDA
        2. Apple MPS
        3. CPU
    """

    if torch.cuda.is_available():
        return torch.device("cuda")

    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        return torch.device("mps")

    return torch.device("cpu")


def getModelState(model: nn.Module) -> dict:
    """
    Return model state dictionary while handling DataParallel models.
    """

    if isinstance(model, nn.DataParallel):
        return model.module.state_dict()

    return model.state_dict()


def saveCheckpoint(
    model: nn.Module,
    checkpointPath,
    epoch: int,
    bestValAuroc: float,
    metadata: dict | None = None,
) -> None:
    """
    Save model parameters together with training information.
    """

    checkpointPath = Path(checkpointPath)
    checkpointPath.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "modelState": getModelState(model),
        "epoch": epoch,
        "bestValAuroc": bestValAuroc,
        "metadata": metadata or {},
    }

    torch.save(checkpoint, checkpointPath)


def readCheckpoint(checkpointPath, device: torch.device) -> dict:
    """
    Read a checkpoint from disk.
    """

    checkpointPath = Path(checkpointPath)

    if not checkpointPath.exists():
        raise FileNotFoundError(
            f"Checkpoint does not exist: {checkpointPath}"
        )

    checkpoint = torch.load(
        checkpointPath,
        map_location=device,
    )

    if "modelState" not in checkpoint:
        raise ValueError(
            f"Checkpoint does not contain 'modelState': {checkpointPath}"
        )

    return checkpoint


def loadCheckpoint(
    model: nn.Module,
    checkpointPath,
    device: torch.device,
) -> dict:
    """
    Load checkpoint parameters into a model.

    Returns the entire checkpoint dictionary so that metadata such as
    epoch and validation AUROC can also be accessed.
    """

    checkpoint = readCheckpoint(
        checkpointPath=checkpointPath,
        device=device,
    )

    targetModel = (
        model.module
        if isinstance(model, nn.DataParallel)
        else model
    )

    targetModel.load_state_dict(checkpoint["modelState"])

    return checkpoint


def sanitizeName(value: str) -> str:
    """
    Convert an arbitrary experiment name into a filesystem-safe string.
    """

    return re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        value,
    )


def saveJson(data, outputPath) -> None:
    """
    Save Python data as formatted JSON.
    """

    outputPath = Path(outputPath)
    outputPath.parent.mkdir(parents=True, exist_ok=True)

    with outputPath.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=4,
        )