"""Numerical sanity checks for confidence intervals and p-value correction."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analyze import (
    compare_to_baseline,
    final_rows_from_log,
    holm_adjust,
    summarize,
    validate_result_set,
)


def test_student_t_interval():
    df = pd.DataFrame(
        {
            "config": ["baseline"] * 3,
            "seed": [0, 1, 2],
            "final_test_acc": [1.0, 2.0, 3.0],
            "generalization_gap": [0.0, 0.0, 0.0],
        }
    )
    result = summarize(df).iloc[0]
    expected_half_width = 4.3026527297 / np.sqrt(3)
    assert np.isclose(result["ci95_test_acc"], expected_half_width)


def test_holm_adjustment():
    raw = np.array([0.01, 0.03, 0.04, 0.20])
    expected = np.array([0.04, 0.09, 0.09, 0.20])
    assert np.allclose(holm_adjust(raw), expected)


def test_mixed_epochs_are_rejected():
    df = pd.DataFrame(
        {
            "config": ["baseline", "dropout"],
            "seed": [0, 0],
            "epochs": [3, 30],
            "metric_definition_version": ["clean_eval_v1", "clean_eval_v1"],
        }
    )
    try:
        validate_result_set(df)
    except ValueError as error:
        assert "mixed epoch counts" in str(error)
    else:
        raise AssertionError("mixed epoch counts were accepted")


def test_training_log_must_contain_every_epoch():
    log = pd.DataFrame(
        {
            "config": ["baseline", "baseline"],
            "seed": [0, 0],
            "epoch": [1, 3],
            "epochs": [3, 3],
            "train_acc": [0.4, 0.6],
            "test_acc": [0.35, 0.55],
            "generalization_gap": [0.05, 0.05],
            "metric_definition_version": ["clean_eval_v1", "clean_eval_v1"],
        }
    )
    try:
        final_rows_from_log(log)
    except ValueError as error:
        assert "incomplete training runs" in str(error)
    else:
        raise AssertionError("an incomplete epoch sequence was accepted")


def test_baseline_comparison_is_paired_by_seed():
    df = pd.DataFrame(
        {
            "config": ["baseline"] * 3 + ["treatment"] * 3,
            "seed": [0, 1, 2, 0, 1, 2],
            "final_test_acc": [1.0, 2.0, 3.0, 2.0, 4.0, 6.0],
        }
    )
    result = compare_to_baseline(df, "baseline").iloc[0]
    differences = np.array([1.0, 2.0, 3.0])
    expected_half_width = 4.3026527297 / np.sqrt(3)

    assert result["n_pairs"] == 3
    assert np.isclose(result["mean_diff_vs_baseline"], differences.mean())
    assert np.isclose(result["ci95_mean_diff"], expected_half_width)


if __name__ == "__main__":
    test_student_t_interval()
    print("PASS: Student-t confidence interval")
    test_holm_adjustment()
    print("PASS: Holm-Bonferroni correction")
    test_mixed_epochs_are_rejected()
    print("PASS: heterogeneous result sets are rejected")
    test_training_log_must_contain_every_epoch()
    print("PASS: incomplete epoch logs are rejected")
    test_baseline_comparison_is_paired_by_seed()
    print("PASS: baseline comparisons pair matching seeds")
