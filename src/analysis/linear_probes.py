"""Linear accessibility tests for coarse and fine labels."""

import warnings

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import CIFAR10_COARSE_TARGETS


def spatially_pool(feature):
    if feature.ndim == 4:
        return feature.mean(dim=(-2, -1))
    if feature.ndim == 2:
        return feature
    raise ValueError("feature must be [batch, channels, height, width] or [batch, dim]")


def extract_layer_features(model, loader, device, layer_names=None):
    names = layer_names or ("stem", "layer1", "layer2", "layer3", "pooled")
    collected = {name: [] for name in names}
    targets = []
    ids = []
    model.eval()

    with torch.no_grad():
        for images, batch_targets, batch_ids in loader:
            _, features = model.forward_with_features(images.to(device))
            for name in names:
                collected[name].append(spatially_pool(features[name]).cpu().numpy())
            targets.append(batch_targets.numpy())
            ids.append(batch_ids.numpy())

    return {
        "features": {
            name: np.concatenate(parts, axis=0) for name, parts in collected.items()
        },
        "targets": np.concatenate(targets),
        "example_ids": np.concatenate(ids),
    }


def coarse_targets(fine_targets):
    return CIFAR10_COARSE_TARGETS[np.asarray(fine_targets, dtype=np.int64)]


def fit_linear_probe(
    train_features,
    train_targets,
    evaluation_features,
    evaluation_targets,
    *,
    max_iter=500,
):
    probe = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0,
            max_iter=max_iter,
            random_state=0,
            solver="lbfgs",
        ),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        probe.fit(train_features, train_targets)
    converged = not any(
        issubclass(warning.category, ConvergenceWarning) for warning in caught
    )
    return {
        "train_accuracy": float(probe.score(train_features, train_targets)),
        "evaluation_accuracy": float(
            probe.score(evaluation_features, evaluation_targets)
        ),
        "iterations": int(np.max(probe[-1].n_iter_)),
        "converged": converged,
    }
