import torch
import torch.nn.functional as F

from src.baseline.metrics import calculateMetrics


def moveBatchToDevice(
    images,
    labels,
    device: torch.device,
):
    """
    Move one batch to the selected computation device.
    """

    images = images.to(
        device,
        non_blocking=True,
    )

    labels = labels.to(
        device,
        non_blocking=True,
    )

    return images, labels


def extractMetadataValue(
    metadata,
    field,
    index,
):
    """
    Extract one metadata value from a collated DataLoader batch.

    Tensor values are converted to ordinary Python scalars so that
    prediction records can later be written safely to CSV or JSON.
    """

    value = metadata[field][index]

    if torch.is_tensor(value):
        return value.item()

    return value


def trainOneEpoch(
    model,
    loader,
    criterion,
    optimizer,
    device: torch.device,
):
    """
    Train the model for exactly one epoch.
    """

    model.train()

    totalLoss = 0.0
    totalCorrect = 0
    totalCount = 0

    for images, labels in loader:
        images, labels = moveBatchToDevice(
            images=images,
            labels=labels,
            device=device,
        )

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)

        loss = criterion(
            logits,
            labels,
        )

        loss.backward()

        optimizer.step()

        batchSize = labels.size(0)

        totalLoss += (
            loss.item() * batchSize
        )

        predictions = logits.argmax(dim=1)

        totalCorrect += (
            predictions == labels
        ).sum().item()

        totalCount += batchSize

    if totalCount == 0:
        raise ValueError(
            "Training loader contained zero samples."
        )

    averageLoss = (
        totalLoss / totalCount
    )

    accuracy = (
        totalCorrect / totalCount
    )

    return averageLoss, accuracy


@torch.no_grad()
def evaluateModel(
    model,
    loader,
    criterion,
    device: torch.device,
):
    """
    Evaluate a model and calculate binary classification metrics.
    """

    model.eval()

    totalLoss = 0.0
    totalCount = 0

    allLabels = []
    allPredictions = []
    allScores = []

    for images, labels in loader:
        images, labels = moveBatchToDevice(
            images=images,
            labels=labels,
            device=device,
        )

        logits = model(images)

        loss = criterion(
            logits,
            labels,
        )

        probabilities = F.softmax(
            logits,
            dim=1,
        )

        fakeProbabilities = (
            probabilities[:, 1]
        )

        predictions = logits.argmax(
            dim=1,
        )

        batchSize = labels.size(0)

        totalLoss += (
            loss.item() * batchSize
        )

        totalCount += batchSize

        allLabels.extend(
            labels.cpu().tolist()
        )

        allPredictions.extend(
            predictions.cpu().tolist()
        )

        allScores.extend(
            fakeProbabilities.cpu().tolist()
        )

    if totalCount == 0:
        raise ValueError(
            "Evaluation loader contained zero samples."
        )

    metrics = calculateMetrics(
        labels=allLabels,
        preds=allPredictions,
        scores=allScores,
    )

    metrics["loss"] = (
        totalLoss / totalCount
    )

    return metrics


@torch.no_grad()
def evaluateModelWithPredictions(
    model,
    loader,
    criterion,
    device: torch.device,
):
    """
    Evaluate the model while preserving one prediction record
    for every individual sample.

    Expected loader output:
        images, labels, metadata

    Returns:
        metrics:
            Aggregate classification metrics for the complete dataset.

        predictionRecords:
            One dictionary for every evaluated image containing both
            model outputs and image metadata.
    """

    model.eval()

    totalLoss = 0.0
    totalCount = 0

    allLabels = []
    allPredictions = []
    allScores = []

    predictionRecords = []

    for images, labels, metadata in loader:
        images, labels = moveBatchToDevice(
            images=images,
            labels=labels,
            device=device,
        )

        logits = model(images)

        loss = criterion(
            logits,
            labels,
        )

        probabilities = F.softmax(
            logits,
            dim=1,
        )

        fakeProbabilities = probabilities[:, 1]

        predictions = logits.argmax(
            dim=1,
        )

        batchSize = labels.size(0)

        totalLoss += (
            loss.item() * batchSize
        )

        totalCount += batchSize

        labelsCpu = labels.cpu().tolist()

        predictionsCpu = (
            predictions.cpu().tolist()
        )

        scoresCpu = (
            fakeProbabilities.cpu().tolist()
        )

        allLabels.extend(labelsCpu)

        allPredictions.extend(
            predictionsCpu
        )

        allScores.extend(
            scoresCpu
        )

        for sampleIndex in range(batchSize):
            record = {
                "imagePath": extractMetadataValue(
                    metadata,
                    "imagePath",
                    sampleIndex,
                ),

                "originalId": extractMetadataValue(
                    metadata,
                    "originalId",
                    sampleIndex,
                ),

                "trueLabel": labelsCpu[
                    sampleIndex
                ],

                "predictedLabel": predictionsCpu[
                    sampleIndex
                ],

                "fakeProbability": scoresCpu[
                    sampleIndex
                ],

                "generator": extractMetadataValue(
                    metadata,
                    "generator",
                    sampleIndex,
                ),

                "manipulationType": extractMetadataValue(
                    metadata,
                    "manipulationType",
                    sampleIndex,
                ),

                "maskType": extractMetadataValue(
                    metadata,
                    "maskType",
                    sampleIndex,
                ),

                "maskPath": extractMetadataValue(
                    metadata,
                    "maskPath",
                    sampleIndex,
                ),

                "cropSize": extractMetadataValue(
                    metadata,
                    "cropSize",
                    sampleIndex,
                ),

                "variationId": extractMetadataValue(
                    metadata,
                    "variationId",
                    sampleIndex,
                ),

                "split": extractMetadataValue(
                    metadata,
                    "split",
                    sampleIndex,
                ),

                "fakeFolder": extractMetadataValue(
                    metadata,
                    "fakeFolder",
                    sampleIndex,
                ),

                "sourceImagePath": extractMetadataValue(
                    metadata,
                    "sourceImagePath",
                    sampleIndex,
                ),

                "sourceMatchType": extractMetadataValue(
                    metadata,
                    "sourceMatchType",
                    sampleIndex,
                ),

                "maskMatchType": extractMetadataValue(
                    metadata,
                    "maskMatchType",
                    sampleIndex,
                ),
            }

            predictionRecords.append(record)

    if totalCount == 0:
        raise ValueError(
            "Evaluation loader contained zero samples."
        )

    if len(predictionRecords) != totalCount:
        raise RuntimeError(
            "Prediction-record count does not match the number of "
            f"evaluated samples: records={len(predictionRecords)}, "
            f"samples={totalCount}."
        )

    metrics = calculateMetrics(
        labels=allLabels,
        preds=allPredictions,
        scores=allScores,
    )

    metrics["loss"] = (
        totalLoss / totalCount
    )

    return metrics, predictionRecords