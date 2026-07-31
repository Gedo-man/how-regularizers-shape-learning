import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from analyze_learning_study import COMPARISON_METRICS
from data import stratified_study_split


def test_stratified_split_is_balanced_disjoint_and_reproducible():
    targets = np.repeat(np.arange(10), 100)
    first = stratified_study_split(
        targets, validation_per_class=10, split_seed=123
    )
    repeated = stratified_study_split(
        targets, validation_per_class=10, split_seed=123
    )
    changed = stratified_study_split(
        targets, validation_per_class=10, split_seed=124
    )

    assert len(first.train_ids) == 900
    assert len(first.validation_ids) == 100
    assert not np.intersect1d(first.train_ids, first.validation_ids).size
    assert np.array_equal(first.train_ids, repeated.train_ids)
    assert first.fingerprint == repeated.fingerprint
    assert first.fingerprint != changed.fingerprint
    assert np.array_equal(
        np.bincount(targets[first.validation_ids], minlength=10),
        np.full(10, 10),
    )


def test_primary_plan_endpoints_are_in_paired_comparisons():
    required = {
        "parameter_l2_norm",
        "validation_pooled_separation",
        "validation_ece",
        "validation_nll",
        "median_first_learning_epoch",
        "mean_forgetting_count",
        "forgetting_margin_spearman",
        "forgetting_centroid_distance_spearman",
    }
    assert required.issubset(COMPARISON_METRICS)
