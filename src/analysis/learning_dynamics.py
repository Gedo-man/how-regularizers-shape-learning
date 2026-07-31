"""First-learning and forgetting-event analysis from compact trajectories."""

from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def compute_learning_events(correct, epoch_numbers=None):
    correct_array = np.asarray(correct, dtype=np.bool_)
    if correct_array.ndim != 2:
        raise ValueError("correct must have shape [epochs, examples]")

    n_epochs, n_examples = correct_array.shape
    epochs = (
        np.arange(1, n_epochs + 1, dtype=np.int16)
        if epoch_numbers is None
        else np.asarray(epoch_numbers, dtype=np.int16)
    )
    if len(epochs) != n_epochs:
        raise ValueError("epoch_numbers must align with correct")

    ever_learned = correct_array.any(axis=0)
    first_positions = correct_array.argmax(axis=0)
    first_learning_epoch = np.full(n_examples, -1, dtype=np.int16)
    first_learning_epoch[ever_learned] = epochs[first_positions[ever_learned]]
    forgetting_count = (
        correct_array[:-1] & ~correct_array[1:]
    ).sum(axis=0, dtype=np.int16)

    return {
        "first_learning_epoch": first_learning_epoch,
        "forgetting_count": forgetting_count,
        "never_learned": ~ever_learned,
        "learned_by_final_epoch": correct_array[-1].copy(),
    }


def per_class_learning_summary(correct, targets, epoch_numbers=None):
    events = compute_learning_events(correct, epoch_numbers=epoch_numbers)
    targets_array = np.asarray(targets, dtype=np.int64)
    rows = []
    for class_id in np.unique(targets_array):
        selected = targets_array == class_id
        learned_epochs = events["first_learning_epoch"][selected]
        learned_epochs = learned_epochs[learned_epochs >= 0]
        rows.append(
            {
                "class_id": int(class_id),
                "examples": int(selected.sum()),
                "median_first_learning_epoch": (
                    float(np.median(learned_epochs))
                    if len(learned_epochs)
                    else np.nan
                ),
                "mean_forgetting_count": float(
                    events["forgetting_count"][selected].mean()
                ),
                "never_learned_fraction": float(
                    events["never_learned"][selected].mean()
                ),
            }
        )
    return rows


def forgetting_associations(correct, final_margin, final_confidence):
    events = compute_learning_events(correct)
    forgetting = events["forgetting_count"]

    def association(values):
        statistic = spearmanr(forgetting, values)
        return {
            "spearman_r": float(statistic.statistic),
            "p_value": float(statistic.pvalue),
        }

    return {
        "forgetting_vs_margin": association(np.asarray(final_margin)),
        "forgetting_vs_confidence": association(np.asarray(final_confidence)),
    }


def load_tracker(path):
    with np.load(Path(path)) as data:
        return {name: data[name] for name in data.files}
