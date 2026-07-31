"""Multiclass NLL, Brier score, reliability bins, and ECE."""

import numpy as np


def probabilities_from_logits(logits):
    logits_array = np.asarray(logits, dtype=np.float64)
    shifted = logits_array - logits_array.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def reliability_bins(probabilities, targets, n_bins=15):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    confidence = probabilities.max(axis=1)
    prediction = probabilities.argmax(axis=1)
    correct = prediction == targets
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []

    for bin_index in range(n_bins):
        lower, upper = edges[bin_index], edges[bin_index + 1]
        if bin_index == n_bins - 1:
            selected = (confidence >= lower) & (confidence <= upper)
        else:
            selected = (confidence >= lower) & (confidence < upper)
        count = int(selected.sum())
        rows.append(
            {
                "bin": bin_index,
                "lower": float(lower),
                "upper": float(upper),
                "count": count,
                "mean_confidence": (
                    float(confidence[selected].mean()) if count else np.nan
                ),
                "accuracy": float(correct[selected].mean()) if count else np.nan,
            }
        )
    return rows


def calibration_metrics(logits, targets, n_bins=15):
    logits_array = np.asarray(logits, dtype=np.float64)
    targets_array = np.asarray(targets, dtype=np.int64)
    probabilities = probabilities_from_logits(logits_array)
    rows = np.arange(len(targets_array))
    true_probability = np.clip(
        probabilities[rows, targets_array],
        np.finfo(np.float64).tiny,
        1.0,
    )
    one_hot = np.eye(probabilities.shape[1])[targets_array]
    bins = reliability_bins(probabilities, targets_array, n_bins=n_bins)
    total = max(len(targets_array), 1)
    ece = sum(
        row["count"]
        / total
        * abs(row["accuracy"] - row["mean_confidence"])
        for row in bins
        if row["count"]
    )

    prediction = probabilities.argmax(axis=1)
    return {
        "accuracy": float((prediction == targets_array).mean()),
        "mean_confidence": float(probabilities.max(axis=1).mean()),
        "nll": float(-np.log(true_probability).mean()),
        "brier": float(np.square(probabilities - one_hot).sum(axis=1).mean()),
        "ece": float(ece),
        "reliability_bins": bins,
    }
