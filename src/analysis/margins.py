"""Decision-margin definitions shared by training and offline analysis."""

import numpy as np


def true_class_margin(logits, targets):
    """Return z_y - max_{k != y}(z_k) for every example."""
    logits_array = np.asarray(logits, dtype=np.float64)
    targets_array = np.asarray(targets, dtype=np.int64)
    if logits_array.ndim != 2:
        raise ValueError("logits must have shape [examples, classes]")
    if len(targets_array) != len(logits_array):
        raise ValueError("targets must align with logits")

    rows = np.arange(len(targets_array))
    true_logits = logits_array[rows, targets_array]
    alternatives = logits_array.copy()
    alternatives[rows, targets_array] = -np.inf
    return true_logits - alternatives.max(axis=1)
