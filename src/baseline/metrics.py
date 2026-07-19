def calculateAuroc(labels, scores):
    """
    Calculate AUROC using the rank-based Mann-Whitney formulation.

    labels:
        0 -> real
        1 -> fake

    scores:
        Predicted probability of the fake class.
    """

    positives = sum(labels)
    negatives = len(labels) - positives

    if positives == 0 or negatives == 0:
        return 0.0

    sortedPairs = sorted(
        zip(scores, labels),
        key=lambda item: item[0],
    )

    rankSum = 0.0
    index = 0

    while index < len(sortedPairs):
        tieEnd = index

        while (
            tieEnd < len(sortedPairs)
            and sortedPairs[tieEnd][0]
            == sortedPairs[index][0]
        ):
            tieEnd += 1

        averageRank = (
            index + 1 + tieEnd
        ) / 2

        positiveLabelsInTie = sum(
            label
            for _, label
            in sortedPairs[index:tieEnd]
        )

        rankSum += (
            positiveLabelsInTie
            * averageRank
        )

        index = tieEnd

    auroc = (
        rankSum
        - positives * (positives + 1) / 2
    ) / (
        positives * negatives
    )

    return auroc


def calculateMetrics(labels, preds, scores):
    """
    Calculate binary classification metrics.

    Positive class:
        1 -> fake / inpainted

    Negative class:
        0 -> real
    """

    if not (
        len(labels)
        == len(preds)
        == len(scores)
    ):
        raise ValueError(
            "labels, preds, and scores must have equal length."
        )

    truePositive = sum(
        1
        for label, pred in zip(labels, preds)
        if label == 1 and pred == 1
    )

    trueNegative = sum(
        1
        for label, pred in zip(labels, preds)
        if label == 0 and pred == 0
    )

    falsePositive = sum(
        1
        for label, pred in zip(labels, preds)
        if label == 0 and pred == 1
    )

    falseNegative = sum(
        1
        for label, pred in zip(labels, preds)
        if label == 1 and pred == 0
    )

    total = len(labels)

    accuracy = (
        (truePositive + trueNegative) / total
        if total > 0
        else 0.0
    )

    precision = (
        truePositive
        / (truePositive + falsePositive)
        if truePositive + falsePositive > 0
        else 0.0
    )

    recall = (
        truePositive
        / (truePositive + falseNegative)
        if truePositive + falseNegative > 0
        else 0.0
    )

    realRecall = (
        trueNegative
        / (trueNegative + falsePositive)
        if trueNegative + falsePositive > 0
        else 0.0
    )

    balancedAccuracy = (
        recall + realRecall
    ) / 2

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    auroc = calculateAuroc(
        labels=labels,
        scores=scores,
    )

    return {
        "sampleCount": total,
        "accuracy": accuracy,
        "balancedAccuracy": balancedAccuracy,
        "precision": precision,
        "recall": recall,
        "realRecall": realRecall,
        "f1": f1,
        "auroc": auroc,
        "truePositive": truePositive,
        "trueNegative": trueNegative,
        "falsePositive": falsePositive,
        "falseNegative": falseNegative,
    }


def printMetrics(prefix: str, metrics: dict) -> None:
    """
    Print classification metrics in one readable line.
    """

    print(
        f"{prefix} "
        f"loss={metrics['loss']:.4f} "
        f"acc={metrics['accuracy']:.4f} "
        f"balancedAcc={metrics['balancedAccuracy']:.4f} "
        f"precision={metrics['precision']:.4f} "
        f"recall={metrics['recall']:.4f} "
        f"realRecall={metrics['realRecall']:.4f} "
        f"f1={metrics['f1']:.4f} "
        f"auroc={metrics['auroc']:.4f}"
    )