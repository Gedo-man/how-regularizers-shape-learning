import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from analysis.calibration import calibration_metrics
from analysis.learning_dynamics import compute_learning_events
from analysis.linear_probes import coarse_targets, fit_linear_probe
from analysis.margins import true_class_margin
from analysis.representation_geometry import representation_geometry
from analysis.robustness import apply_corruption


def test_true_class_margin_uses_strongest_alternative():
    logits = np.array([[4.0, 1.0, 3.0], [0.0, -1.0, 2.0]])
    margins = true_class_margin(logits, np.array([0, 1]))
    assert np.allclose(margins, [1.0, -3.0])


def test_learning_events_follow_correct_to_incorrect_definition():
    correct = np.array(
        [
            [0, 1, 0],
            [1, 1, 0],
            [1, 0, 0],
            [0, 1, 0],
        ],
        dtype=bool,
    )
    events = compute_learning_events(correct)
    assert np.array_equal(events["first_learning_epoch"], [2, 1, -1])
    assert np.array_equal(events["forgetting_count"], [1, 1, 0])
    assert np.array_equal(events["never_learned"], [False, False, True])


def test_calibration_metrics_match_simple_probabilities():
    logits = np.array([[8.0, -8.0], [-8.0, 8.0]])
    metrics = calibration_metrics(logits, np.array([0, 1]), n_bins=5)
    assert metrics["accuracy"] == 1.0
    assert metrics["nll"] < 1e-6
    assert metrics["brier"] < 1e-12
    assert metrics["ece"] < 1e-6
    assert sum(row["count"] for row in metrics["reliability_bins"]) == 2


def test_representation_geometry_detects_separated_classes():
    features = np.array(
        [
            [-2.1, 0.0],
            [-1.9, 0.1],
            [1.9, 0.0],
            [2.1, -0.1],
        ]
    )
    geometry = representation_geometry(features, np.array([0, 0, 1, 1]))
    assert geometry["separation_ratio"] > 100
    assert geometry["nearest_centroid_accuracy"] == 1.0


def test_fixed_corruptions_are_shape_preserving_and_reproducible():
    import torch

    images = torch.zeros(2, 3, 32, 32)
    first = apply_corruption(images, "gaussian_noise", seed=12)
    repeated = apply_corruption(images, "gaussian_noise", seed=12)
    assert first.shape == images.shape
    assert torch.equal(first, repeated)
    assert apply_corruption(images, "gaussian_blur").shape == images.shape
    assert apply_corruption(images, "brightness").shape == images.shape


def test_linear_probe_and_coarse_label_mapping():
    train_features = np.array(
        [[-2.0, 0.0], [-1.0, 0.1], [1.0, 0.0], [2.0, -0.1]]
    )
    train_targets = np.array([0, 0, 1, 1])
    result = fit_linear_probe(
        train_features,
        train_targets,
        train_features,
        train_targets,
        max_iter=100,
    )
    assert result["evaluation_accuracy"] == 1.0
    assert result["converged"] is True
    assert np.array_equal(coarse_targets([0, 2, 8, 9]), [0, 1, 0, 0])
