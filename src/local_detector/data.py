from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from projectstarter import (
    buildSamples,
    seedWorker,
    validateNoCrossSplitLeakage,
    validateSamples,
)


SPLIT_NAMES = (
    "training",
    "validation",
    "testing",
)


class PatchAwareDataset(Dataset):
    """
    Dataset for patch-aware inpainting detection.

    Each sample returns:

        imageTensor
        imageLabel
        patchTargets
        metadata

    imageTensor
        Shape:

            [3, inputSize, inputSize]

    imageLabel
        Scalar tensor:

            0 = real
            1 = fake

    patchTargets
        Flattened manipulation targets with shape:

            [numberOfPatches]

        For a ViT-B/16 at 224 x 224:

            [196]

        Each value represents the fraction of manipulated pixels inside
        that patch:

            0.0 = no manipulated pixels
            1.0 = entire patch is manipulated

        Intermediate values occur when a mask boundary passes through
        only part of the patch.

    metadata
        Dictionary containing the original sample information.
    """

    def __init__(
        self,
        samples: list[dict[str, Any]],
        transform,
        patchGridSize: tuple[int, int] = (
            14,
            14,
        ),
    ):
        if not samples:
            raise ValueError(
                "samples cannot be empty."
            )

        if transform is None:
            raise ValueError(
                "transform cannot be None."
            )

        if (
            not isinstance(
                patchGridSize,
                tuple,
            )
            or len(
                patchGridSize
            )
            != 2
        ):
            raise TypeError(
                "patchGridSize must be a tuple "
                "(gridHeight, gridWidth)."
            )

        gridHeight = int(
            patchGridSize[0]
        )

        gridWidth = int(
            patchGridSize[1]
        )

        if (
            gridHeight <= 0
            or gridWidth <= 0
        ):
            raise ValueError(
                "patchGridSize values must be positive."
            )

        self.samples = samples

        self.transform = transform

        self.patchGridSize = (
            gridHeight,
            gridWidth,
        )

        self.patchCount = (
            gridHeight
            * gridWidth
        )

    def __len__(
        self,
    ) -> int:
        return len(
            self.samples
        )

    def loadImage(
        self,
        sample: dict[str, Any],
    ) -> Image.Image:
        """
        Load the real or fake classification image.
        """

        imagePathValue = sample.get(
            "imagePath"
        )

        if imagePathValue is None:
            raise KeyError(
                "Sample is missing imagePath."
            )

        imagePath = Path(
            str(
                imagePathValue
            )
        )

        if not imagePath.exists():
            raise FileNotFoundError(
                "Image file does not exist:\n"
                f"{imagePath}"
            )

        with Image.open(
            imagePath
        ) as openedImage:
            image = (
                openedImage
                .convert("RGB")
                .copy()
            )

        return image

    def loadMask(
        self,
        sample: dict[str, Any],
        imageSize: tuple[int, int],
    ) -> Image.Image:
        """
        Load the ground-truth manipulation mask.

        Real images receive an all-zero mask because no region is
        manipulated.

        Fake images must have a valid maskPath.
        """

        label = int(
            sample["label"]
        )

        if label == 0:
            return Image.new(
                mode="L",
                size=imageSize,
                color=0,
            )

        if label != 1:
            raise ValueError(
                "Unexpected image label. "
                f"Expected 0 or 1, received {label}."
            )

        maskPathValue = sample.get(
            "maskPath",
            "",
        )

        if maskPathValue is None:
            maskPathValue = ""

        maskPathText = str(
            maskPathValue
        ).strip()

        if not maskPathText:
            raise RuntimeError(
                "Fake sample has no maskPath.\n"
                f"Image: {sample.get('imagePath', '')}"
            )

        maskPath = Path(
            maskPathText
        )

        if not maskPath.exists():
            raise FileNotFoundError(
                "Mask file does not exist:\n"
                f"{maskPath}\n"
                f"Image: {sample.get('imagePath', '')}"
            )

        with Image.open(
            maskPath
        ) as openedMask:
            mask = (
                openedMask
                .convert("L")
                .copy()
            )

        # The mask and image may originate from different saved
        # resolutions. Before paired preprocessing, align the mask with
        # the loaded image's spatial dimensions.
        if mask.size != imageSize:
            nearestResampling = (
                Image.Resampling.NEAREST
                if hasattr(
                    Image,
                    "Resampling",
                )
                else Image.NEAREST
            )

            mask = mask.resize(
                imageSize,
                resample=nearestResampling,
            )

        return mask

    def buildPatchTargets(
        self,
        maskTensor: torch.Tensor,
    ) -> torch.Tensor:
        """
        Convert a pixel-level mask into soft patch-level targets.

        Input shape:

            [1, inputSize, inputSize]

        Output shape:

            [numberOfPatches]
        """

        if not torch.is_tensor(
            maskTensor
        ):
            raise TypeError(
                "maskTensor must be a torch.Tensor."
            )

        if (
            maskTensor.ndim != 3
            or maskTensor.shape[0] != 1
        ):
            raise RuntimeError(
                "Expected maskTensor with shape "
                "[1, height, width], "
                f"received {tuple(maskTensor.shape)}."
            )

        patchTargets = (
            F.adaptive_avg_pool2d(
                maskTensor.unsqueeze(
                    dim=0
                ),
                output_size=(
                    self.patchGridSize
                ),
            )
            .squeeze(
                dim=0
            )
            .squeeze(
                dim=0
            )
        )

        patchTargets = patchTargets.flatten()

        if (
            patchTargets.numel()
            != self.patchCount
        ):
            raise RuntimeError(
                "Unexpected number of patch targets.\n"
                f"Expected: {self.patchCount}\n"
                f"Received: {patchTargets.numel()}"
            )

        if not torch.isfinite(
            patchTargets
        ).all():
            raise RuntimeError(
                "Patch targets contain NaN or infinity."
            )

        if (
            patchTargets.min().item()
            < 0.0
            or patchTargets.max().item()
            > 1.0
        ):
            raise RuntimeError(
                "Patch targets must be in [0, 1]."
            )

        return patchTargets.float()

    def buildMetadata(
        self,
        sample: dict[str, Any],
        index: int,
    ) -> dict[str, str]:
        """
        Convert sample metadata to strings.

        String conversion ensures that PyTorch's default DataLoader
        collation can batch metadata reliably.
        """

        metadata = {
            str(key): (
                ""
                if value is None
                else str(value)
            )
            for key, value in sample.items()
        }

        metadata[
            "datasetIndex"
        ] = str(
            index
        )

        metadata[
            "patchGridHeight"
        ] = str(
            self.patchGridSize[0]
        )

        metadata[
            "patchGridWidth"
        ] = str(
            self.patchGridSize[1]
        )

        metadata[
            "patchCount"
        ] = str(
            self.patchCount
        )

        return metadata

    def __getitem__(
        self,
        index: int,
    ):
        sample = self.samples[
            index
        ]

        if "label" not in sample:
            raise KeyError(
                "Sample is missing label."
            )

        label = int(
            sample["label"]
        )

        if label not in {
            0,
            1,
        }:
            raise ValueError(
                "Sample label must be 0 or 1."
            )

        image = self.loadImage(
            sample
        )

        mask = self.loadMask(
            sample=sample,
            imageSize=image.size,
        )

        (
            imageTensor,
            maskTensor,
        ) = self.transform(
            image,
            mask,
        )

        patchTargets = self.buildPatchTargets(
            maskTensor
        )

        labelTensor = torch.tensor(
            label,
            dtype=torch.long,
        )

        # A real sample should contain no positive patch targets.
        if (
            label == 0
            and patchTargets.max().item()
            > 0.0
        ):
            raise RuntimeError(
                "Real sample received a non-zero patch target.\n"
                f"Image: {sample.get('imagePath', '')}"
            )

        # A fake image should normally contain at least one manipulated
        # patch. If not, the mask matching or mask preprocessing is wrong.
        if (
            label == 1
            and patchTargets.max().item()
            <= 0.0
        ):
            raise RuntimeError(
                "Fake sample produced an all-zero patch target.\n"
                f"Image: {sample.get('imagePath', '')}\n"
                f"Mask : {sample.get('maskPath', '')}"
            )

        metadata = self.buildMetadata(
            sample=sample,
            index=index,
        )

        return (
            imageTensor,
            labelTensor,
            patchTargets,
            metadata,
        )


def resolveDatasetRoot(
    rootPath: str | Path | None = None,
) -> Path:
    """
    Resolve the dataset root.

    Resolution priority:

    1. Explicit rootPath argument.
    2. TGIF_DATA_ROOT environment variable.
    3. Search the current directory and its parents for:
           data/orig
           data/masks
    4. Search for a directory that itself contains:
           orig
           masks
    """

    if rootPath is not None:
        resolvedRoot = (
            Path(
                rootPath
            )
            .expanduser()
            .resolve()
        )

    elif os.getenv(
        "TGIF_DATA_ROOT"
    ):
        resolvedRoot = (
            Path(
                os.environ[
                    "TGIF_DATA_ROOT"
                ]
            )
            .expanduser()
            .resolve()
        )

    else:
        currentPath = Path.cwd().resolve()

        candidates = []

        for directory in (
            currentPath,
            *currentPath.parents,
        ):
            candidates.append(
                directory / "data"
            )

            candidates.append(
                directory
            )

        resolvedRoot = None

        for candidate in candidates:
            if (
                (
                    candidate
                    / "orig"
                ).is_dir()
                and (
                    candidate
                    / "masks"
                ).is_dir()
            ):
                resolvedRoot = (
                    candidate.resolve()
                )

                break

        if resolvedRoot is None:
            searchedPaths = "\n".join(
                str(candidate)
                for candidate in candidates
            )

            raise FileNotFoundError(
                "Could not locate the dataset root.\n"
                "Pass --root or set TGIF_DATA_ROOT.\n\n"
                f"Searched:\n{searchedPaths}"
            )

    if not resolvedRoot.exists():
        raise FileNotFoundError(
            "Dataset root does not exist:\n"
            f"{resolvedRoot}"
        )

    if not resolvedRoot.is_dir():
        raise NotADirectoryError(
            "Dataset root is not a directory:\n"
            f"{resolvedRoot}"
        )

    requiredDirectories = [
        resolvedRoot / "orig",
        resolvedRoot / "masks",
    ]

    missingDirectories = [
        path
        for path in requiredDirectories
        if not path.is_dir()
    ]

    if missingDirectories:
        raise FileNotFoundError(
            "Dataset root is missing required directories:\n"
            + "\n".join(
                str(path)
                for path in missingDirectories
            )
        )

    return resolvedRoot


def prepareLocalDetectorSamples(
    fakeFolder: str,
    seed: int = 42,
    balanced: bool = True,
    rootPath: str | Path | None = None,
    allowMetadataFallback: bool = False,
):
    """
    Reuse projectstarter.py to construct and validate the samples.

    Returns
    -------
    tuple
        samplesBySplit
        countsBySplit
        datasetInfo
        resolvedRoot
    """

    if not fakeFolder.strip():
        raise ValueError(
            "fakeFolder cannot be empty."
        )

    resolvedRoot = resolveDatasetRoot(
        rootPath
    )

    (
        samplesBySplit,
        countsBySplit,
        datasetInfo,
    ) = buildSamples(
        rootPath=resolvedRoot,
        fakeFolderName=fakeFolder,
        balanced=balanced,
        seed=seed,
    )

    validateSamples(
        samplesBySplit=samplesBySplit,
        countsBySplit=countsBySplit,
        fakeFolderName=fakeFolder,
        fakePath=datasetInfo[
            "fakePath"
        ],
        allowMetadataFallback=(
            allowMetadataFallback
        ),
    )

    validateNoCrossSplitLeakage(
        samplesBySplit
    )

    validateSampleSplits(
        samplesBySplit
    )

    return (
        samplesBySplit,
        countsBySplit,
        datasetInfo,
        resolvedRoot,
    )


def validateSampleSplits(
    samplesBySplit: dict[str, list[dict]],
) -> None:
    """
    Check that training, validation, and testing splits exist and are
    non-empty.
    """

    for splitName in SPLIT_NAMES:
        if splitName not in samplesBySplit:
            raise RuntimeError(
                f"Missing required split: {splitName}"
            )

        samples = samplesBySplit[
            splitName
        ]

        if len(samples) == 0:
            raise RuntimeError(
                f"Split contains zero samples: {splitName}"
            )

        labels = {
            int(sample["label"])
            for sample in samples
        }

        if not labels.issubset(
            {
                0,
                1,
            }
        ):
            raise RuntimeError(
                "Unexpected labels in split "
                f"{splitName}: {sorted(labels)}"
            )

        if len(labels) < 2:
            raise RuntimeError(
                f"Split {splitName} does not contain both classes."
            )


def buildLoader(
    dataset: PatchAwareDataset,
    batchSize: int,
    workers: int,
    shuffle: bool,
    seed: int,
    dropLast: bool = False,
) -> DataLoader:
    """
    Build a deterministic DataLoader.

    Training uses shuffle=True.
    Validation and testing use shuffle=False.
    """

    if batchSize <= 0:
        raise ValueError(
            "batchSize must be greater than zero."
        )

    if workers < 0:
        raise ValueError(
            "workers cannot be negative."
        )

    generator = torch.Generator()

    generator.manual_seed(
        seed
    )

    return DataLoader(
        dataset,
        batch_size=batchSize,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=dropLast,
        worker_init_fn=seedWorker,
        generator=generator,
    )


def buildLocalDetectorLoaders(
    samplesBySplit: dict[str, list[dict]],
    trainingTransform,
    evaluationTransform,
    patchGridSize: tuple[int, int],
    batchSize: int,
    workers: int,
    seed: int,
):
    """
    Build datasets and loaders for all three splits.
    """

    datasetsBySplit = {}

    loadersBySplit = {}

    for splitName in SPLIT_NAMES:
        transform = (
            trainingTransform
            if splitName == "training"
            else evaluationTransform
        )

        dataset = PatchAwareDataset(
            samples=samplesBySplit[
                splitName
            ],
            transform=transform,
            patchGridSize=patchGridSize,
        )

        loader = buildLoader(
            dataset=dataset,
            batchSize=batchSize,
            workers=workers,
            shuffle=(
                splitName
                == "training"
            ),
            seed=seed,
            dropLast=False,
        )

        datasetsBySplit[
            splitName
        ] = dataset

        loadersBySplit[
            splitName
        ] = loader

    return (
        datasetsBySplit,
        loadersBySplit,
    )


def buildSingleSplitLoader(
    samples: list[dict],
    transform,
    patchGridSize: tuple[int, int],
    batchSize: int,
    workers: int,
    seed: int,
):
    """
    Build a deterministic loader for one evaluation split.

    This is used later by clean evaluation and corruption robustness.
    """

    dataset = PatchAwareDataset(
        samples=samples,
        transform=transform,
        patchGridSize=patchGridSize,
    )

    loader = buildLoader(
        dataset=dataset,
        batchSize=batchSize,
        workers=workers,
        shuffle=False,
        seed=seed,
        dropLast=False,
    )

    return (
        dataset,
        loader,
    )


def printDatasetSummary(
    samplesBySplit: dict[str, list[dict]],
    patchGridSize: tuple[int, int],
) -> None:
    """
    Print split sizes and class counts.
    """

    print("\n" + "=" * 88)
    print("PATCH-AWARE DATASET SUMMARY")
    print("=" * 88)

    print(
        f"Patch grid               : "
        f"{patchGridSize[0]} x {patchGridSize[1]}"
    )

    print(
        f"Patches per image         : "
        f"{patchGridSize[0] * patchGridSize[1]}"
    )

    for splitName in SPLIT_NAMES:
        samples = samplesBySplit[
            splitName
        ]

        realCount = sum(
            int(
                sample["label"]
            )
            == 0
            for sample in samples
        )

        fakeCount = sum(
            int(
                sample["label"]
            )
            == 1
            for sample in samples
        )

        print(
            f"\n{splitName.upper()}"
        )

        print(
            f"  Total samples           : "
            f"{len(samples)}"
        )

        print(
            f"  Real samples            : "
            f"{realCount}"
        )

        print(
            f"  Fake samples            : "
            f"{fakeCount}"
        )

    print("\n" + "=" * 88)


def validateLoaderBatch(
    loader: DataLoader,
    expectedPatchCount: int,
) -> None:
    """
    Smoke-test one DataLoader batch.
    """

    try:
        batch = next(
            iter(loader)
        )

    except StopIteration as error:
        raise RuntimeError(
            "DataLoader contains zero batches."
        ) from error

    if (
        not isinstance(
            batch,
            (list, tuple),
        )
        or len(batch) != 4
    ):
        raise RuntimeError(
            "Expected batch containing:\n"
            "    images, labels, patchTargets, metadata"
        )

    (
        images,
        labels,
        patchTargets,
        metadata,
    ) = batch

    if images.ndim != 4:
        raise RuntimeError(
            "Expected images with shape [B, C, H, W], "
            f"received {tuple(images.shape)}."
        )

    if labels.ndim != 1:
        raise RuntimeError(
            "Expected labels with shape [B], "
            f"received {tuple(labels.shape)}."
        )

    if patchTargets.ndim != 2:
        raise RuntimeError(
            "Expected patchTargets with shape [B, N], "
            f"received {tuple(patchTargets.shape)}."
        )

    if (
        patchTargets.shape[1]
        != expectedPatchCount
    ):
        raise RuntimeError(
            "Unexpected number of patch targets.\n"
            f"Expected: {expectedPatchCount}\n"
            f"Received: {patchTargets.shape[1]}"
        )

    if not isinstance(
        metadata,
        dict,
    ):
        raise TypeError(
            "Collated metadata must be a dictionary."
        )

    if not (
        images.shape[0]
        == labels.shape[0]
        == patchTargets.shape[0]
    ):
        raise RuntimeError(
            "Image, label, and patch-target batch sizes differ."
        )

    print("\n" + "=" * 88)
    print("PATCH-AWARE DATALOADER SMOKE TEST")
    print("=" * 88)

    print(
        f"Image batch shape         : "
        f"{tuple(images.shape)}"
    )

    print(
        f"Label batch shape         : "
        f"{tuple(labels.shape)}"
    )

    print(
        f"Patch-target shape        : "
        f"{tuple(patchTargets.shape)}"
    )

    print(
        f"Patch-target minimum      : "
        f"{patchTargets.min().item():.4f}"
    )

    print(
        f"Patch-target maximum      : "
        f"{patchTargets.max().item():.4f}"
    )

    print(
        f"Metadata field count      : "
        f"{len(metadata)}"
    )

    print("=" * 88)