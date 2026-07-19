from pathlib import Path
import csv


PREDICTION_FIELDS = [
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


def makeCsvSafe(value):
    """
    Convert one prediction-record value into a CSV-safe value.

    Rules:
        None        -> ""
        Path        -> string path
        float       -> preserved as float
        int         -> preserved as int
        everything else -> string representation when necessary
    """

    if value is None:
        return ""

    if isinstance(value, Path):
        return str(value)

    return value


def validatePredictionRecords(predictionRecords):
    """
    Validate prediction records before writing them to CSV.

    Checks:
        1. At least one prediction record exists.
        2. Every record is a dictionary.
        3. Every required field is present.
        4. trueLabel and predictedLabel are valid binary labels.
        5. fakeProbability is numeric and lies in [0, 1].
    """

    if not predictionRecords:
        raise ValueError(
            "No prediction records were provided."
        )

    errors = []

    for index, record in enumerate(predictionRecords):
        if not isinstance(record, dict):
            errors.append(
                f"Record {index} is not a dictionary."
            )
            continue

        missingFields = [
            field
            for field in PREDICTION_FIELDS
            if field not in record
        ]

        if missingFields:
            errors.append(
                f"Record {index} is missing fields: "
                + ", ".join(missingFields)
            )
            continue

        trueLabel = record["trueLabel"]
        predictedLabel = record["predictedLabel"]
        fakeProbability = record["fakeProbability"]

        if trueLabel not in (0, 1):
            errors.append(
                f"Record {index} has invalid trueLabel={trueLabel}."
            )

        if predictedLabel not in (0, 1):
            errors.append(
                f"Record {index} has invalid "
                f"predictedLabel={predictedLabel}."
            )

        try:
            probabilityValue = float(fakeProbability)
        except (TypeError, ValueError):
            errors.append(
                f"Record {index} has non-numeric "
                f"fakeProbability={fakeProbability}."
            )
        else:
            if not 0.0 <= probabilityValue <= 1.0:
                errors.append(
                    f"Record {index} has fakeProbability outside "
                    f"[0, 1]: {probabilityValue}."
                )

    if errors:
        raise ValueError(
            "Prediction-record validation failed:\n  - "
            + "\n  - ".join(errors)
        )


def savePredictionsCsv(
    predictionRecords,
    outputPath,
):
    """
    Save one prediction row per evaluated image.

    Parameters
    ----------
    predictionRecords:
        List of dictionaries returned by
        evaluateModelWithPredictions().

    outputPath:
        Destination path for predictions.csv.

    Returns
    -------
    Path
        The resolved output path.
    """

    validatePredictionRecords(
        predictionRecords
    )

    outputPath = Path(outputPath)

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

        for record in predictionRecords:
            safeRecord = {
                field: makeCsvSafe(
                    record.get(field)
                )
                for field in PREDICTION_FIELDS
            }

            writer.writerow(
                safeRecord
            )

    return outputPath


def printPredictionSummary(
    predictionRecords,
):
    """
    Print a compact summary of the saved prediction records.
    """

    validatePredictionRecords(
        predictionRecords
    )

    totalCount = len(
        predictionRecords
    )

    realCount = sum(
        record["trueLabel"] == 0
        for record in predictionRecords
    )

    fakeCount = sum(
        record["trueLabel"] == 1
        for record in predictionRecords
    )

    correctCount = sum(
        record["trueLabel"]
        == record["predictedLabel"]
        for record in predictionRecords
    )

    incorrectCount = (
        totalCount - correctCount
    )

    falsePositiveCount = sum(
        record["trueLabel"] == 0
        and record["predictedLabel"] == 1
        for record in predictionRecords
    )

    falseNegativeCount = sum(
        record["trueLabel"] == 1
        and record["predictedLabel"] == 0
        for record in predictionRecords
    )

    print("\n" + "=" * 88)
    print("PER-IMAGE PREDICTION SUMMARY")
    print("=" * 88)

    print(
        f"Total prediction records  : "
        f"{totalCount}"
    )

    print(
        f"Real images               : "
        f"{realCount}"
    )

    print(
        f"Fake images               : "
        f"{fakeCount}"
    )

    print(
        f"Correct predictions       : "
        f"{correctCount}"
    )

    print(
        f"Incorrect predictions     : "
        f"{incorrectCount}"
    )

    print(
        f"False positives           : "
        f"{falsePositiveCount}"
    )

    print(
        f"False negatives           : "
        f"{falseNegativeCount}"
    )

    print("=" * 88)