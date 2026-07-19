from pathlib import Path

from projectstarter import (
    buildDataLoaders,
    buildSamples,
    findProjectRoot,
    printCrossSplitLeakageSummary,
    printDatasetSummary,
    validateNoCrossSplitLeakage,
    validateSamples,
)


def prepareBaselineData(
    root=None,
    fakeFolder="sd2-sp",
    batchSize=32,
    workers=4,
    seed=42,
    balanced=True,
    pinMemory=False,
    allowMetadataFallback=False,
    printSummary=True,
    returnTestMetadata=False,
):
    """
    Prepare and validate all TGIF datasets and DataLoaders required by
    the ResNet-18 baseline.

    This function deliberately reuses the dataset pipeline implemented
    in projectstarter.py instead of duplicating TGIF parsing logic.
    """

    rootPath = (
        Path(root).resolve()
        if root is not None
        else findProjectRoot()
    )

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

    if printSummary:
        printDatasetSummary(
            samplesBySplit=samplesBySplit,
            countsBySplit=countsBySplit,
            datasetInfo=datasetInfo,
        )

    validateSamples(
        samplesBySplit=samplesBySplit,
        countsBySplit=countsBySplit,
        fakeFolderName=fakeFolder,
        fakePath=datasetInfo["fakePath"],
        allowMetadataFallback=allowMetadataFallback,
    )

    overlaps = validateNoCrossSplitLeakage(
        samplesBySplit
    )

    if printSummary:
        printCrossSplitLeakageSummary(
            overlaps
        )

    (
        datasetsBySplit,
        loadersBySplit,
    ) = buildDataLoaders(
        samplesBySplit=samplesBySplit,
        batchSize=batchSize,
        workers=workers,
        seed=seed,
        pinMemory=pinMemory,
        returnMetadataBySplit={
            "training": False,
            "validation": False,
            "testing": returnTestMetadata,
        },
    )

    return {
        "rootPath": rootPath,
        "samplesBySplit": samplesBySplit,
        "countsBySplit": countsBySplit,
        "datasetInfo": datasetInfo,
        "datasetsBySplit": datasetsBySplit,
        "loadersBySplit": loadersBySplit,
        "overlaps": overlaps,
    }