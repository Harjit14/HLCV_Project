from pathlib import Path
from collections import Counter
import argparse
import random
import re

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image


imageExtensions = {".jpg", ".jpeg", ".png", ".webp"}
splitNames = ("training", "validation", "testing")

# ---------------------------------------------------------------------------
# Shared-system dataset paths
# ---------------------------------------------------------------------------

# Hard-coded for the current Lightning Studio shared environment.
DATA_ROOT_PATH = Path("/teamspace/studios/this_studio/data")
ORIG_ROOT_PATH = DATA_ROOT_PATH / "orig"
MASKS_ROOT_PATH = DATA_ROOT_PATH / "masks"

# Kept for compatibility with existing function signatures.
startPath = DATA_ROOT_PATH


# ---------------------------------------------------------------------------
# DataLoader reproducibility helper
# ---------------------------------------------------------------------------

def seedWorker(workerId):
    """
    Seed Python's random module independently inside each DataLoader worker.

    The workerId argument is required by PyTorch's worker_init_fn interface.
    """
    del workerId  # The worker-specific PyTorch seed already encodes the worker id.
    workerSeed = torch.initial_seed() % (2 ** 32)
    random.seed(workerSeed)


# ---------------------------------------------------------------------------
# Dataset discovery
# ---------------------------------------------------------------------------

def findProjectRoot(startPath=startPath):
    """
    Return the hard-coded TGIF dataset root used on the shared system.

    Expected structure:

        /teamspace/studios/this_studio/data/
        ├── orig/
        ├── masks/
        ├── ps-sp/
        ├── sd2-fr/
        └── sdxl-fr/

    An explicit startPath can still be supplied for compatibility, but when
    omitted the shared-system DATA_ROOT_PATH constant is used.
    """
    rootPath = Path(startPath).expanduser().resolve()

    if not rootPath.exists():
        raise FileNotFoundError(
            "The configured dataset root does not exist:\n"
            f"  {rootPath}\n\n"
            "Expected shared-system path:\n"
            f"  {DATA_ROOT_PATH}"
        )

    if not rootPath.is_dir():
        raise NotADirectoryError(
            f"Configured dataset root is not a directory: {rootPath}"
        )

    missingRequiredFolders = [
        folderName
        for folderName in ("orig", "masks")
        if not (rootPath / folderName).is_dir()
    ]

    if missingRequiredFolders:
        raise FileNotFoundError(
            "Configured dataset root is missing required folders:\n"
            + "\n".join(
                f"  - {folderName}"
                for folderName in missingRequiredFolders
            )
            + f"\nDataset root: {rootPath}"
        )

    return rootPath
def findDatasetFolder(rootPath, folderName):
    """
    Find one dataset folder using a case-insensitive folder-name match.

    Direct children of rootPath are preferred. If no direct match exists,
    the search falls back to a recursive lookup. Multiple matches are treated
    as an error because silently choosing one could load the wrong dataset.
    """
    rootPath = Path(rootPath)
    targetName = folderName.lower()

    directMatches = [
        path
        for path in rootPath.iterdir()
        if path.is_dir() and path.name.lower() == targetName
    ]

    if len(directMatches) == 1:
        return directMatches[0]

    if len(directMatches) > 1:
        raise RuntimeError(
            f"Found multiple direct dataset folders matching '{folderName}': "
            + ", ".join(str(path) for path in directMatches)
        )

    recursiveMatches = [
        path
        for path in rootPath.rglob("*")
        if path.is_dir() and path.name.lower() == targetName
    ]

    if not recursiveMatches:
        raise FileNotFoundError(
            f"Could not find dataset folder '{folderName}' under {rootPath}."
        )

    if len(recursiveMatches) > 1:
        raise RuntimeError(
            f"Found multiple dataset folders matching '{folderName}': "
            + ", ".join(str(path) for path in recursiveMatches)
        )

    return recursiveMatches[0]


def listImages(folderPath):
    """Return all supported image files below folderPath in deterministic order."""
    folderPath = Path(folderPath)

    if not folderPath.exists():
        return []

    return sorted(
        path
        for path in folderPath.rglob("*")
        if path.is_file() and path.suffix.lower() in imageExtensions
    )

def buildFilenameIndex(folderPath):
    """
    Build a recursive mapping:

        filename -> list of full paths

    Multiple copies of the same filename are allowed because the shared
    dataset may place the same underlying COCO image in several category
    folders, for example:

        refrigerator/368900_orig_1024.png
        chair/368900_orig_1024.png

    Candidate paths are sorted deterministically.
    """

    folderPath = Path(folderPath)

    if not folderPath.exists():
        return {}

    filenameIndex = {}

    for path in folderPath.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in imageExtensions:
            continue

        filename = path.name

        filenameIndex.setdefault(
            filename,
            [],
        ).append(path)

    # Keep deterministic ordering.
    for filename in filenameIndex:
        filenameIndex[filename] = sorted(
            filenameIndex[filename],
            key=lambda path: str(path),
        )

    return filenameIndex

def getIndexedPath(
    filenameIndex,
    filename,
):
    """
    Return one deterministic path for a filename.

    The filename index may contain multiple copies of the same underlying
    COCO image because the dataset is organized by object categories.

    The lexicographically first path is selected consistently.
    """

    candidatePaths = filenameIndex.get(
        filename,
        [],
    )

    if not candidatePaths:
        return None

    return candidatePaths[0]

# ---------------------------------------------------------------------------
# Metadata parsing
# ---------------------------------------------------------------------------

def extractOriginalId(filename):
    """Extract the underlying COCO ID from a real or fake filename."""
    if "_orig" in filename:
        return filename.split("_orig", 1)[0]

    if "_mask_" in filename:
        return filename.split("_mask_", 1)[0]

    raise ValueError(f"Could not extract original ID from filename: {filename}")


def parseRealImageMetadata(imagePath, splitName):
    """
    Parse one original image.

    Supported filenames:
        {coco_id}_orig.png
        {coco_id}_orig_512.png
        {coco_id}_orig_1024.png
    """
    filename = imagePath.name
    originalId = extractOriginalId(filename)

    cropMatch = re.search(r"_orig_(512|1024)\.[^.]+$", filename)
    cropSize = int(cropMatch.group(1)) if cropMatch else None

    validUncropped = re.search(r"_orig\.[^.]+$", filename) is not None
    validCropped = cropMatch is not None

    if not (validUncropped or validCropped):
        raise ValueError(
            "Real-image filename does not match the expected naming convention: "
            f"{filename}"
        )

    return {
        "imagePath": imagePath,
        "label": 0,
        "originalId": originalId,
        "sourceImagePath": imagePath,
        "sourceMatchType": "exact",
        "expectedSourceImagePath": imagePath,
        "generator": "real",
        "manipulationType": "real",
        "maskType": None,
        "maskPath": None,
        "maskMatchType": "not_applicable",
        "expectedMaskPath": None,
        "cropSize": cropSize,
        "variationId": None,
        "split": splitName,
        "fakeFolder": None,
    }


def parseFakeImageMetadata(imagePath, fakeFolderName, splitName):
    """
    Parse metadata from one inpainted-image filename.

    The folder name determines whether the manipulation is spliced (sp) or
    fully regenerated (fr). The filename provides the COCO ID, mask type,
    optional 512/1024 crop size, and variation ID.
    """
    filename = imagePath.name
    originalId = extractOriginalId(filename)
    folderNameLower = fakeFolderName.lower()

    if folderNameLower.endswith("-sp"):
        manipulationType = "sp"
    elif folderNameLower.endswith("-fr"):
        manipulationType = "fr"
    else:
        raise ValueError(
            f"Could not determine manipulation type from folder: {fakeFolderName}"
        )

    maskMatch = re.search(r"_mask_(bbox|segm|random)", filename)
    if not maskMatch:
        raise ValueError(
            f"Could not determine mask type from filename: {filename}"
        )
    maskType = maskMatch.group(1)

    variationMatch = re.search(r"_(0|1|2)\.[^.]+$", filename)
    if not variationMatch:
        raise ValueError(
            f"Could not determine variation ID from filename: {filename}"
        )
    variationId = int(variationMatch.group(1))

    cropMatch = re.search(r"-(512|1024)_", filename)
    cropSize = int(cropMatch.group(1)) if cropMatch else None

    generator = folderNameLower
    if generator.endswith("-sp") or generator.endswith("-fr"):
        generator = generator[:-3]
    generator = generator.replace("-random", "")

    return {
        "imagePath": imagePath,
        "label": 1,
        "originalId": originalId,
        "sourceImagePath": None,
        "sourceMatchType": "missing",
        "expectedSourceImagePath": None,
        "generator": generator,
        "manipulationType": manipulationType,
        "maskType": maskType,
        "maskPath": None,
        "maskMatchType": "missing",
        "expectedMaskPath": None,
        "cropSize": cropSize,
        "variationId": variationId,
        "split": splitName,
        "fakeFolder": fakeFolderName,
    }


def determineExpectedRealCrop(fakeImages, fakeFolderName):
    """
    Determine which real-image variant should be used with the selected fake set.

    Spliced datasets use uncropped originals.
    Fully regenerated datasets must reveal exactly one crop size (512 or 1024)
    through their filenames.
    """
    folderNameLower = fakeFolderName.lower()

    if folderNameLower.endswith("-sp"):
        return None

    if not folderNameLower.endswith("-fr"):
        raise ValueError(
            f"Cannot determine expected real-image crop for folder: {fakeFolderName}"
        )

    cropSizes = set()

    for imagePath in fakeImages:
        cropMatch = re.search(r"-(512|1024)_", imagePath.name)
        if cropMatch:
            cropSizes.add(int(cropMatch.group(1)))

    if not cropSizes:
        raise ValueError(
            f"No 512/1024 crop size could be inferred from fully regenerated "
            f"folder '{fakeFolderName}'."
        )

    if len(cropSizes) != 1:
        raise ValueError(
            f"Expected one crop size for '{fakeFolderName}', but found: "
            f"{sorted(cropSizes)}"
        )

    return next(iter(cropSizes))


def filterRealImagesForExpectedCrop(realImages, expectedCropSize, splitName):
    """
    Keep only the real-image variant compatible with the selected fake dataset.

    expectedCropSize=None  -> {coco_id}_orig.png
    expectedCropSize=512   -> {coco_id}_orig_512.png
    expectedCropSize=1024  -> {coco_id}_orig_1024.png
    """
    compatibleImages = []

    for imagePath in realImages:
        metadata = parseRealImageMetadata(imagePath, splitName)

        if metadata["cropSize"] == expectedCropSize:
            compatibleImages.append(imagePath)

    return compatibleImages


# ---------------------------------------------------------------------------
# Exact/fallback matching for source images and masks
# ---------------------------------------------------------------------------

def resolveSourceImagePath(
    sourceFilenameIndex,
    originalId,
    cropSize,
):
    """
    Match one fake image to its corresponding original source image
    using a recursive filename index.

    Exact matches:

        cropSize=None
            -> {id}_orig.png

        cropSize=512
            -> {id}_orig_512.png

        cropSize=1024
            -> {id}_orig_1024.png

    For cropped fake images, the uncropped original is allowed only
    as an explicit fallback.
    """

    if cropSize is None:
        exactFilename = (
            f"{originalId}_orig.png"
        )

        fallbackFilenames = []

    else:
        exactFilename = (
            f"{originalId}_orig_{cropSize}.png"
        )

        fallbackFilenames = [
            f"{originalId}_orig.png",
        ]

    exactPath = getIndexedPath(
        filenameIndex=sourceFilenameIndex,
        filename=exactFilename,
        )

    if exactPath is not None:
        return (
            exactPath,
            "exact",
            exactPath,
        )

    for fallbackFilename in fallbackFilenames:
        fallbackPath = getIndexedPath(
            filenameIndex=sourceFilenameIndex,
            filename=fallbackFilename,
            )
        
        if fallbackPath is not None:
            return (
                fallbackPath,
                "fallback",
                exactFilename,
            )

    return (
        None,
        "missing",
        exactFilename,
    )


def deriveExpectedMaskFilename(fakeFilename):
    """
    Recover the exact mask filename embedded in a fake-image filename.

    Examples:
        123_mask_segm.png_ps_mask.png_sd2_0.png
            -> 123_mask_segm.png_ps_mask.png

        123_mask_bbox.png_ps_1.png
            -> 123_mask_bbox.png

        123_mask_segm.png_sdxl-1024_2.png
            -> 123_mask_segm.png

        123_mask_random.png_flux1dev_1.png
            -> 123_mask_random.png
    """
    photoshopAdaptedMarker = ".png_ps_mask.png_"
    photoshopGeneratedMarker = ".png_ps_"

    if photoshopAdaptedMarker in fakeFilename:
        prefix = fakeFilename.split(photoshopAdaptedMarker, 1)[0]
        return prefix + ".png_ps_mask.png"

    if photoshopGeneratedMarker in fakeFilename:
        prefix = fakeFilename.split(photoshopGeneratedMarker, 1)[0]
        return prefix + ".png"

    if ".png_" in fakeFilename:
        prefix = fakeFilename.split(".png_", 1)[0]
        return prefix + ".png"

    raise ValueError(
        f"Could not derive the expected mask filename from fake image: {fakeFilename}"
    )


def resolveMaskPath(
    maskFilenameIndex,
    originalId,
    maskType,
    cropSize,
    fakeFilename,
):
    """
    Match one fake image to its corresponding mask using a recursive
    filename index.

    Multiple copies of the same mask filename are allowed because the
    same underlying COCO image may appear in multiple category folders.
    """

    expectedMaskFilename = deriveExpectedMaskFilename(
        fakeFilename
    )

    exactPath = getIndexedPath(
        filenameIndex=maskFilenameIndex,
        filename=expectedMaskFilename,
    )

    if exactPath is not None:
        return (
            exactPath,
            "exact",
            exactPath,
        )

    fallbackFilenames = []

    standardMaskFilename = (
        f"{originalId}_mask_{maskType}.png"
    )

    if standardMaskFilename != expectedMaskFilename:
        fallbackFilenames.append(
            standardMaskFilename
        )

    if cropSize is not None:
        cropSpecificMaskFilename = (
            f"{originalId}_mask_{maskType}_{cropSize}.png"
        )

        genericCropMaskFilename = (
            f"{originalId}_mask_{cropSize}.png"
        )

        if cropSpecificMaskFilename != expectedMaskFilename:
            fallbackFilenames.append(
                cropSpecificMaskFilename
            )

        if genericCropMaskFilename != expectedMaskFilename:
            fallbackFilenames.append(
                genericCropMaskFilename
            )

    photoshopMaskFilename = (
        f"{originalId}_mask_{maskType}.png_ps_mask.png"
    )

    if photoshopMaskFilename != expectedMaskFilename:
        fallbackFilenames.append(
            photoshopMaskFilename
        )

    seen = set()
    uniqueFallbackFilenames = []

    for filename in fallbackFilenames:
        if filename not in seen:
            seen.add(filename)

            uniqueFallbackFilenames.append(
                filename
            )

    for fallbackFilename in uniqueFallbackFilenames:
        fallbackPath = getIndexedPath(
            filenameIndex=maskFilenameIndex,
            filename=fallbackFilename,
        )

        if fallbackPath is not None:
            return (
                fallbackPath,
                "fallback",
                expectedMaskFilename,
            )

    return (
        None,
        "missing",
        expectedMaskFilename,
    )
   

# ---------------------------------------------------------------------------
# Sample construction and validation
# ---------------------------------------------------------------------------

def buildSamples(rootPath, fakeFolderName="ps-sp", balanced=True, seed=42):
    """
    Build structured sample dictionaries for training, validation, and testing.

    This function does not create PyTorch DataLoaders and does not train a model.
    Its responsibility is dataset discovery, metadata construction, balancing,
    source matching, and mask matching.
    """
    rootPath = Path(rootPath)

    origPath = findDatasetFolder(rootPath, "orig")
    masksPath = findDatasetFolder(rootPath, "masks")
    fakePath = findDatasetFolder(rootPath, fakeFolderName)

    samplesBySplit = {}
    countsBySplit = {}

    for splitIndex, splitName in enumerate(splitNames):
        realSplitPath = (
        origPath / splitName
        )
        maskSplitPath = (
        masksPath / splitName
        )
        fakeSplitPath = (
        fakePath / splitName
        )
        allRealImages = listImages(
        realSplitPath
        )
        fakeImages = listImages(
        fakeSplitPath
        )
        
        sourceFilenameIndex = buildFilenameIndex(
        realSplitPath
        )
        
        maskFilenameIndex = buildFilenameIndex(
        maskSplitPath
        )

        if fakeImages:
            expectedRealCrop = determineExpectedRealCrop(
                fakeImages=fakeImages,
                fakeFolderName=fakePath.name,
            )
        else:
            expectedRealCrop = None

        compatibleRealImages = filterRealImagesForExpectedCrop(
            realImages=allRealImages,
            expectedCropSize=expectedRealCrop,
            splitName=splitName,
        )

        availableRealAllVariants = len(allRealImages)
        availableRealCompatible = len(compatibleRealImages)
        availableFake = len(fakeImages)

        realImages = compatibleRealImages

        if balanced:
            sampleCount = min(len(realImages), len(fakeImages))
            randomGenerator = random.Random(seed + splitIndex)

            if len(realImages) > sampleCount:
                realImages = randomGenerator.sample(realImages, sampleCount)

            if len(fakeImages) > sampleCount:
                fakeImages = randomGenerator.sample(fakeImages, sampleCount)

        realSamples = [
            parseRealImageMetadata(
                imagePath=imagePath,
                splitName=splitName,
            )
            for imagePath in realImages
        ]

        fakeSamples = []

        for imagePath in fakeImages:
            sample = parseFakeImageMetadata(
                imagePath=imagePath,
                fakeFolderName=fakePath.name,
                splitName=splitName,
            )

            (
                sample["sourceImagePath"],
                sample["sourceMatchType"],
                sample["expectedSourceImagePath"],
            ) = resolveSourceImagePath(
                sourceFilenameIndex=sourceFilenameIndex,
                originalId=sample["originalId"],
                cropSize=sample["cropSize"],
            )

            (
                sample["maskPath"],
                sample["maskMatchType"],
                sample["expectedMaskPath"],
            ) = resolveMaskPath(
                maskFilenameIndex=maskFilenameIndex,
                 originalId=sample["originalId"],
                 maskType=sample["maskType"],
                 cropSize=sample["cropSize"],
                 fakeFilename=imagePath.name,
            )

            fakeSamples.append(sample)

        samplesBySplit[splitName] = realSamples + fakeSamples

        countsBySplit[splitName] = {
            "expectedRealCrop": expectedRealCrop,
            "availableRealAllVariants": availableRealAllVariants,
            "availableRealCompatible": availableRealCompatible,
            "availableFake": availableFake,
            "real": len(realSamples),
            "fake": len(fakeSamples),
            "uniqueRealOriginalIds": len(
                {sample["originalId"] for sample in realSamples}
            ),
            "uniqueFakeOriginalIds": len(
                {sample["originalId"] for sample in fakeSamples}
            ),
            "exactMasks": sum(
                sample["maskMatchType"] == "exact"
                for sample in fakeSamples
            ),
            "fallbackMasks": sum(
                sample["maskMatchType"] == "fallback"
                for sample in fakeSamples
            ),
            "missingMasks": sum(
                sample["maskMatchType"] == "missing"
                for sample in fakeSamples
            ),
            "exactSources": sum(
                sample["sourceMatchType"] == "exact"
                for sample in fakeSamples
            ),
            "fallbackSources": sum(
                sample["sourceMatchType"] == "fallback"
                for sample in fakeSamples
            ),
            "missingSources": sum(
                sample["sourceMatchType"] == "missing"
                for sample in fakeSamples
            ),
        }

    datasetInfo = {
        "rootPath": rootPath,
        "origPath": origPath,
        "masksPath": masksPath,
        "fakePath": fakePath,
        "requestedFakeFolder": fakeFolderName,
        "resolvedFakeFolder": fakePath.name,
        "balanced": balanced,
        "seed": seed,
    }

    return samplesBySplit, countsBySplit, datasetInfo


def validateSamples(
    samplesBySplit,
    countsBySplit,
    fakeFolderName,
    fakePath,
    allowMetadataFallback=False,
):
    """Validate class presence, metadata matches, and duplicate sample paths."""
    errors = []

    for splitName, counts in countsBySplit.items():
        if counts["real"] == 0 or counts["fake"] == 0:
            errors.append(
                f"{splitName}: one class is missing "
                f"(real={counts['real']}, fake={counts['fake']})"
            )

        if counts["missingMasks"] > 0:
            errors.append(
                f"{splitName}: {counts['missingMasks']} fake images have no matched mask"
            )

        if counts["missingSources"] > 0:
            errors.append(
                f"{splitName}: {counts['missingSources']} fake images have no matched source image"
            )

        if not allowMetadataFallback:
            if counts["fallbackMasks"] > 0:
                errors.append(
                    f"{splitName}: {counts['fallbackMasks']} masks required fallback matching"
                )

            if counts["fallbackSources"] > 0:
                errors.append(
                    f"{splitName}: {counts['fallbackSources']} source images required fallback matching"
                )

        imagePaths = [
            str(sample["imagePath"])
            for sample in samplesBySplit[splitName]
        ]

        if len(imagePaths) != len(set(imagePaths)):
            errors.append(
                f"{splitName}: duplicate image paths were found in the final sample list"
            )

    if errors:
        message = (
            "\nDataset validation failed:\n  - "
            + "\n  - ".join(errors)
            + f"\nRequested fake folder: {fakeFolderName}"
            + f"\nResolved fake folder: {fakePath}"
        )

        if not allowMetadataFallback:
            message += (
                "\nFallback matching is disabled by default. "
                "Use --allowMetadataFallback only after inspecting why exact "
                "matches are unavailable."
            )

        raise ValueError(message)


def validateNoCrossSplitLeakage(samplesBySplit):
    """Check whether the same underlying COCO ID appears in different splits."""
    originalIdsBySplit = {
        splitName: {
            sample["originalId"]
            for sample in samples
        }
        for splitName, samples in samplesBySplit.items()
    }

    overlaps = {
        "training-validation": (
            originalIdsBySplit["training"]
            & originalIdsBySplit["validation"]
        ),
        "training-testing": (
            originalIdsBySplit["training"]
            & originalIdsBySplit["testing"]
        ),
        "validation-testing": (
            originalIdsBySplit["validation"]
            & originalIdsBySplit["testing"]
        ),
    }

    badOverlaps = {
        name: ids
        for name, ids in overlaps.items()
        if ids
    }

    if badOverlaps:
        details = "; ".join(
            f"{name}={len(ids)} overlapping original IDs"
            for name, ids in badOverlaps.items()
        )

        raise ValueError(
            "Cross-split leakage detected based on original COCO IDs: "
            + details
        )

    return overlaps


# ---------------------------------------------------------------------------
# Dataset summary printing
# ---------------------------------------------------------------------------

def printDatasetSummary(samplesBySplit, countsBySplit, datasetInfo):
    print("\n" + "=" * 88)
    print("DATASET LOADING AND METADATA SUMMARY")
    print("=" * 88)

    print(f"Dataset root              : {datasetInfo['rootPath']}")
    print(f"Original-image folder     : {datasetInfo['origPath']}")
    print(f"Mask folder               : {datasetInfo['masksPath']}")
    print(f"Requested fake folder     : {datasetInfo['requestedFakeFolder']}")
    print(f"Resolved fake folder      : {datasetInfo['fakePath']}")
    print(
        f"Dataset mode              : "
        f"{'balanced' if datasetInfo['balanced'] else 'full'}"
    )
    print(f"Sampling seed             : {datasetInfo['seed']}")

    for splitName in splitNames:
        counts = countsBySplit[splitName]
        splitSamples = samplesBySplit[splitName]

        realSamples = [
            sample
            for sample in splitSamples
            if sample["label"] == 0
        ]
        fakeSamples = [
            sample
            for sample in splitSamples
            if sample["label"] == 1
        ]

        expectedCropText = (
            "uncropped"
            if counts["expectedRealCrop"] is None
            else str(counts["expectedRealCrop"])
        )

        generatorCounts = Counter(sample["generator"] for sample in fakeSamples)
        manipulationCounts = Counter(
            sample["manipulationType"]
            for sample in fakeSamples
        )
        maskTypeCounts = Counter(sample["maskType"] for sample in fakeSamples)
        cropCounts = Counter(
            "uncropped" if sample["cropSize"] is None else str(sample["cropSize"])
            for sample in fakeSamples
        )
        variationCounts = Counter(
            sample["variationId"]
            for sample in fakeSamples
        )

        print("\n" + "-" * 88)
        print(f"SPLIT: {splitName.upper()}")
        print("-" * 88)
        print(f"Expected real variant     : {expectedCropText}")
        print(
            f"Real images found         : "
            f"{counts['availableRealAllVariants']} total variants"
        )
        print(
            f"Compatible real images    : "
            f"{counts['availableRealCompatible']}"
        )
        print(f"Fake images found         : {counts['availableFake']}")
        print(
            f"Samples actually used     : "
            f"real={counts['real']}, fake={counts['fake']}, "
            f"total={counts['real'] + counts['fake']}"
        )
        print(
            f"Unique original IDs used  : "
            f"real={counts['uniqueRealOriginalIds']}, "
            f"fake={counts['uniqueFakeOriginalIds']}"
        )
        print(
            f"Source-image matches      : "
            f"exact={counts['exactSources']}, "
            f"fallback={counts['fallbackSources']}, "
            f"missing={counts['missingSources']}"
        )
        print(
            f"Mask matches              : "
            f"exact={counts['exactMasks']}, "
            f"fallback={counts['fallbackMasks']}, "
            f"missing={counts['missingMasks']}"
        )
        print(f"Generator counts          : {dict(generatorCounts)}")
        print(f"Manipulation counts       : {dict(manipulationCounts)}")
        print(f"Mask-type counts          : {dict(maskTypeCounts)}")
        print(f"Fake crop-size counts     : {dict(cropCounts)}")
        print(f"Variation-ID counts       : {dict(variationCounts)}")

        realExample = realSamples[0] if realSamples else None
        fakeExample = fakeSamples[0] if fakeSamples else None

        if realExample is not None:
            print("\nExample real sample:")
            print(f"  imagePath               : {realExample['imagePath']}")
            print(f"  originalId              : {realExample['originalId']}")
            print(f"  cropSize                : {realExample['cropSize']}")

        if fakeExample is not None:
            print("\nExample fake sample:")
            print(f"  imagePath               : {fakeExample['imagePath']}")
            print(f"  originalId              : {fakeExample['originalId']}")
            print(f"  generator               : {fakeExample['generator']}")
            print(f"  manipulationType        : {fakeExample['manipulationType']}")
            print(f"  maskType                : {fakeExample['maskType']}")
            print(f"  cropSize                : {fakeExample['cropSize']}")
            print(f"  variationId             : {fakeExample['variationId']}")
            print(f"  sourceImagePath         : {fakeExample['sourceImagePath']}")
            print(f"  sourceMatchType         : {fakeExample['sourceMatchType']}")
            print(
                f"  expectedSourceImagePath : "
                f"{fakeExample['expectedSourceImagePath']}"
            )
            print(f"  maskPath                : {fakeExample['maskPath']}")
            print(f"  maskMatchType           : {fakeExample['maskMatchType']}")
            print(f"  expectedMaskPath        : {fakeExample['expectedMaskPath']}")

    print("\n" + "=" * 88)


def printCrossSplitLeakageSummary(overlaps):
    print("CROSS-SPLIT ORIGINAL-ID CHECK")
    print("=" * 88)

    for name, ids in overlaps.items():
        print(f"{name:<28}: {len(ids)} overlapping original IDs")

    print("=" * 88)


# ---------------------------------------------------------------------------
# PyTorch dataset and transforms
# ---------------------------------------------------------------------------

class TgifBinaryDataset(Dataset):
    def __init__(self, samples, transform=None, returnMetadata = False):
        self.samples = samples
        self.transform = transform
        self.returnMetadata = returnMetadata

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        imagePath = sample["imagePath"]
        label = sample["label"]

        with Image.open(imagePath) as image:
            image = image.convert("RGB")

        if self.transform:
            image = self.transform(image)
        #Stage 4 updations for metadata
        labelTensor = torch.tensor(
            label,
            dtype=torch.long,
        )

        # Standard training/validation behaviour.
        if not self.returnMetadata:
            return image, labelTensor

        # Metadata must be DataLoader-collatable.
        # Path objects are converted to strings and None becomes "".
        metadata = self._prepareMetadata(sample)

        return image, labelTensor, metadata

    @staticmethod
    def _prepareMetadata(sample):
        """
        Convert sample metadata into values that can be safely collated by
        PyTorch's default DataLoader collator.

        Metadata is used only for analysis and CSV output, so all values are
        represented as strings. The actual classification label remains a
        separate torch.long tensor.
        """

        metadataFields = [
            "imagePath",
            "originalId",
            "sourceImagePath",
            "sourceMatchType",
            "expectedSourceImagePath",
            "generator",
            "manipulationType",
            "maskType",
            "maskPath",
            "maskMatchType",
            "expectedMaskPath",
            "cropSize",
            "variationId",
            "split",
            "fakeFolder",
        ]

        metadata = {}

        for field in metadataFields:
            value = sample.get(field)

            if value is None:
                metadata[field] = ""
            else:
                metadata[field] = str(value)

        return metadata


def buildTransforms():
    """
    Build the initial baseline transforms while keeping the full image visible.

    RandomResizedCrop is intentionally not used because it could remove a small
    inpainted region while the sample still keeps the fake label.
    """
    trainTransform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    evalTransform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return trainTransform, evalTransform


def buildDataLoaders(
    samplesBySplit,
    batchSize=32,
    workers=4,
    seed=42,
    pinMemory=False,
    returnMetadataBySplit=None,
):
    """
    Build datasets and DataLoaders for training, validation, and testing.

    returnMetadataBySplit example:

        {
            "training": False,
            "validation": False,
            "testing": True,
        }

    When omitted, metadata is not returned for any split.
    """

    if returnMetadataBySplit is None:
        returnMetadataBySplit = {
            "training": False,
            "validation": False,
            "testing": False,
        }

    trainTransform, evalTransform = buildTransforms()

    datasetsBySplit = {
        "training": TgifBinaryDataset(
            samples=samplesBySplit["training"],
            transform=trainTransform,
            returnMetadata=returnMetadataBySplit.get(
                "training",
                False,
            ),
        ),

        "validation": TgifBinaryDataset(
            samples=samplesBySplit["validation"],
            transform=evalTransform,
            returnMetadata=returnMetadataBySplit.get(
                "validation",
                False,
            ),
        ),

        "testing": TgifBinaryDataset(
            samples=samplesBySplit["testing"],
            transform=evalTransform,
            returnMetadata=returnMetadataBySplit.get(
                "testing",
                False,
            ),
        ),
    }

    trainGenerator = torch.Generator()
    trainGenerator.manual_seed(seed)

    loadersBySplit = {
        "training": DataLoader(
            datasetsBySplit["training"],
            batch_size=batchSize,
            shuffle=True,
            num_workers=workers,
            pin_memory=pinMemory,
            worker_init_fn=seedWorker,
            generator=trainGenerator,
        ),

        "validation": DataLoader(
            datasetsBySplit["validation"],
            batch_size=batchSize,
            shuffle=False,
            num_workers=workers,
            pin_memory=pinMemory,
            worker_init_fn=seedWorker,
        ),

        "testing": DataLoader(
            datasetsBySplit["testing"],
            batch_size=batchSize,
            shuffle=False,
            num_workers=workers,
            pin_memory=pinMemory,
            worker_init_fn=seedWorker,
        ),
    }

    return datasetsBySplit, loadersBySplit


def runDataLoaderSmokeTest(loadersBySplit):
    """
    Load one batch from each split to verify that image opening, transforms,
    batching, and labels work before any training code is run elsewhere.
    """
    print("\n" + "=" * 88)
    print("PYTORCH DATALOADER SMOKE TEST")
    print("=" * 88)

    for splitName in splitNames:
        loader = loadersBySplit[splitName]

        try:
            images, labels = next(iter(loader))
        except StopIteration as error:
            raise ValueError(
                f"The {splitName} DataLoader is empty."
            ) from error

        labelCounts = Counter(labels.tolist())

        print(f"{splitName:<12}:")
        print(f"  image batch shape       : {tuple(images.shape)}")
        print(f"  label batch shape       : {tuple(labels.shape)}")
        print(f"  image dtype             : {images.dtype}")
        print(f"  label dtype             : {labels.dtype}")
        print(f"  labels in first batch   : {dict(labelCounts)}")
        print(f"  number of batches       : {len(loader)}")

    print("=" * 88)
    print("DataLoader smoke test passed successfully.")


# ---------------------------------------------------------------------------
# Validation-only main entry point (Stage 2)
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            "TGIF dataset loading, metadata validation, leakage checks, "
            "and DataLoader smoke testing"
        )
    )

    parser.add_argument(
        "--root",
        type=str,
        default=None,
        help=(
            "Optional dataset-root override. By default, the hard-coded "
            f"shared-system path is used: {DATA_ROOT_PATH}"
        ),
    )
    parser.add_argument(
        "--fakeFolder",
        type=str,
        default="ps-sp",
        help=(
            "Fake-image folder under the shared data root. "
            "Examples: ps-sp, sd2-fr, sdxl-fr."
        ),
    )
    parser.add_argument("--batchSize", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fullDataset", action="store_true")
    parser.add_argument(
        "--allowMetadataFallback",
        action="store_true",
        help=(
            "Allow fallback source/mask matches. By default, any fallback "
            "match causes validation to fail."
        ),
    )
    parser.add_argument(
        "--skipLoaderSmokeTest",
        action="store_true",
        help=(
            "Skip loading one transformed batch from each split. Metadata and "
            "leakage validation still run."
        ),
    )

    args = parser.parse_args()

    if args.batchSize <= 0:
        raise ValueError("--batchSize must be greater than 0.")

    if args.workers < 0:
        raise ValueError("--workers must be 0 or greater.")

    rootPath = findProjectRoot(
        startPath=(
            Path(args.root).resolve()
            if args.root
            else DATA_ROOT_PATH
        )
    )

    print(f"\nResolved dataset root: {rootPath}")

    samplesBySplit, countsBySplit, datasetInfo = buildSamples(
        rootPath=rootPath,
        fakeFolderName=args.fakeFolder,
        balanced=not args.fullDataset,
        seed=args.seed,
    )

    # Print all discovered metadata before raising validation errors so that
    # incorrect paths or naming assumptions remain visible in the terminal.
    printDatasetSummary(
        samplesBySplit=samplesBySplit,
        countsBySplit=countsBySplit,
        datasetInfo=datasetInfo,
    )
    print("\n" + "=" * 88)
    print("FALLBACK MASK MATCH DETAILS")
    print("=" * 88)
    for splitName, samples in samplesBySplit.items():
        for sample in samples:
            if (
                sample["label"] == 1 and sample["maskMatchType"] == "fallback"
                ):
                print(f"\nSplit                    : {splitName}")
                print(f"Image path               : {sample['imagePath']}")
                print(f"Original ID              : {sample['originalId']}")
                print(f"Mask type                : {sample['maskType']}")
                print(f"Matched mask path        : {sample['maskPath']}")
                print(f"Expected exact mask path : {sample['expectedMaskPath']}")
                print(f"Mask match type          : {sample['maskMatchType']}")
    print("=" * 88)

    validateSamples(
        samplesBySplit=samplesBySplit,
        countsBySplit=countsBySplit,
        fakeFolderName=args.fakeFolder,
        fakePath=datasetInfo["fakePath"],
        allowMetadataFallback=args.allowMetadataFallback,
    )

    overlaps = validateNoCrossSplitLeakage(samplesBySplit)
    printCrossSplitLeakageSummary(overlaps)

    print("\nMetadata and split validation passed successfully.")

    if not args.skipLoaderSmokeTest:
        datasetsBySplit, loadersBySplit = buildDataLoaders(
            samplesBySplit=samplesBySplit,
            batchSize=args.batchSize,
            workers=args.workers,
            seed=args.seed,
            pinMemory=False,
        )

        print("\nDataset sizes after validation:")
        for splitName in splitNames:
            print(
                f"  {splitName:<12}: "
                f"samples={len(datasetsBySplit[splitName])}, "
                f"batches={len(loadersBySplit[splitName])}"
            )

        runDataLoaderSmokeTest(loadersBySplit)

    print("\n" + "=" * 88)
    print("STAGE 2 DATA VALIDATION COMPLETE")
    print("No model was created and no training was performed in this file.")
    print("=" * 88)


if __name__ == "__main__":
    main()