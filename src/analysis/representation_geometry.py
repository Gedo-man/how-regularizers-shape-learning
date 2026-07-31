"""Quantitative class geometry; projection plots are deliberately secondary."""

import numpy as np
from sklearn.neighbors import KNeighborsClassifier


def class_centroids(features, targets):
    features_array = np.asarray(features, dtype=np.float64)
    targets_array = np.asarray(targets, dtype=np.int64)
    classes = np.unique(targets_array)
    centroids = np.stack(
        [features_array[targets_array == class_id].mean(axis=0) for class_id in classes]
    )
    return classes, centroids


def distance_to_class_centroid(features, targets):
    features_array = np.asarray(features, dtype=np.float64)
    targets_array = np.asarray(targets, dtype=np.int64)
    classes, centroids = class_centroids(features_array, targets_array)
    lookup = {class_id: position for position, class_id in enumerate(classes)}
    assigned = np.stack([centroids[lookup[target]] for target in targets_array])
    return np.linalg.norm(features_array - assigned, axis=1)


def nearest_centroid_accuracy(
    reference_features,
    reference_targets,
    evaluation_features=None,
    evaluation_targets=None,
):
    reference_features = np.asarray(reference_features, dtype=np.float64)
    reference_targets = np.asarray(reference_targets, dtype=np.int64)
    evaluation_features = (
        reference_features
        if evaluation_features is None
        else np.asarray(evaluation_features, dtype=np.float64)
    )
    evaluation_targets = (
        reference_targets
        if evaluation_targets is None
        else np.asarray(evaluation_targets, dtype=np.int64)
    )
    classes, centroids = class_centroids(reference_features, reference_targets)
    squared_distances = (
        np.square(evaluation_features[:, None, :] - centroids[None, :, :]).sum(axis=2)
    )
    prediction = classes[squared_distances.argmin(axis=1)]
    return float((prediction == evaluation_targets).mean())


def knn_accuracy(
    reference_features,
    reference_targets,
    evaluation_features,
    evaluation_targets,
    neighbors=5,
):
    classifier = KNeighborsClassifier(n_neighbors=neighbors, n_jobs=-1)
    classifier.fit(reference_features, reference_targets)
    return float(classifier.score(evaluation_features, evaluation_targets))


def representation_geometry(features, targets):
    features_array = np.asarray(features, dtype=np.float64)
    targets_array = np.asarray(targets, dtype=np.int64)
    classes, centroids = class_centroids(features_array, targets_array)
    global_mean = features_array.mean(axis=0)

    within_trace = 0.0
    between_trace = 0.0
    for position, class_id in enumerate(classes):
        class_features = features_array[targets_array == class_id]
        within_trace += np.square(class_features - centroids[position]).sum()
        between_trace += len(class_features) * np.square(
            centroids[position] - global_mean
        ).sum()

    centroid_norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    normalized = centroids / np.clip(centroid_norms, 1e-12, None)
    cosine_matrix = normalized @ normalized.T
    off_diagonal = cosine_matrix[~np.eye(len(classes), dtype=bool)]

    return {
        "within_scatter_trace": float(within_trace),
        "between_scatter_trace": float(between_trace),
        "separation_ratio": float(between_trace / max(within_trace, 1e-12)),
        "mean_centroid_cosine": float(off_diagonal.mean()),
        "nearest_centroid_accuracy": nearest_centroid_accuracy(
            features_array, targets_array
        ),
        "classes": classes,
        "centroids": centroids,
    }
