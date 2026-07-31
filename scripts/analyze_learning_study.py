#!/usr/bin/env python3
"""Aggregate compact v2 run artifacts into readable public evidence tables."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analysis.calibration import calibration_metrics
from analysis.learning_dynamics import (
    compute_learning_events,
    per_class_learning_summary,
)
from data import CIFAR10_CLASSES


PRIMARY_CONDITIONS = (
    "baseline",
    "weight_decay",
    "label_smoothing",
    "dropout",
)
PRIMARY_SEEDS = (0, 1, 2, 3, 4)
COMPARISON_METRICS = (
    "test_accuracy",
    "validation_nll",
    "validation_ece",
    "parameter_l2_norm",
    "train_pooled_separation",
    "validation_pooled_separation",
    "median_first_learning_epoch",
    "mean_forgetting_count",
    "never_learned_fraction",
    "forgetting_margin_spearman",
    "forgetting_centroid_distance_spearman",
)


def ci95_half_width(values):
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return np.nan
    return float(
        stats.t.ppf(0.975, df=len(values) - 1)
        * values.std(ddof=1)
        / np.sqrt(len(values))
    )


def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running = 0.0
    total = len(p_values)
    for rank, original_index in enumerate(order):
        candidate = (total - rank) * p_values[original_index]
        running = max(running, candidate)
        adjusted[original_index] = min(running, 1.0)
    return adjusted


def safe_spearman(left, right):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.std() == 0 or right.std() == 0:
        return np.nan
    return float(stats.spearmanr(left, right).statistic)


def snapshot_metrics(path):
    with np.load(path) as snapshot:
        return calibration_metrics(
            snapshot["logits"].astype(np.float32),
            snapshot["targets"],
        )


def analyze_run(run_directory):
    with (run_directory / "complete.json").open() as source:
        completion = json.load(source)
    with (run_directory / "metadata.json").open() as source:
        metadata = json.load(source)
    epoch_log = pd.read_csv(run_directory / "epoch_log.csv")
    final_epoch = epoch_log.sort_values("epoch").iloc[-1]

    with np.load(run_directory / "train_examples.npz") as tracker:
        example_ids = tracker["example_ids"]
        targets = tracker["targets"]
        correct = tracker["correct"]
        final_margin = tracker["margin"][-1].astype(np.float32)
        final_confidence = tracker["confidence"][-1].astype(np.float32)
        events = compute_learning_events(correct, tracker["epoch"])

    with np.load(run_directory / "train_final_geometry.npz") as geometry:
        if not np.array_equal(example_ids, geometry["example_ids"]):
            raise ValueError(f"ID misalignment in {run_directory}")
        centroid_distance = geometry["centroid_distance"].astype(np.float32)

    with (run_directory / "final_representation.json").open() as source:
        representation = json.load(source)
    with (run_directory / "robustness.json").open() as source:
        robustness = json.load(source)
    test = snapshot_metrics(run_directory / "test_final.npz")
    learned_epochs = events["first_learning_epoch"]
    learned_epochs = learned_epochs[learned_epochs >= 0]

    run_row = {
        "config": completion["config"],
        "seed": int(completion["seed"]),
        "epochs": int(completion["epochs"]),
        "test_accuracy": test["accuracy"],
        "test_nll": test["nll"],
        "test_brier": test["brier"],
        "test_ece": test["ece"],
        "validation_accuracy": float(final_epoch["validation_acc"]),
        "validation_nll": float(final_epoch["validation_nll"]),
        "validation_brier": float(final_epoch["validation_brier"]),
        "validation_ece": float(final_epoch["validation_ece"]),
        "validation_mean_margin": float(final_epoch["validation_mean_margin"]),
        "parameter_l2_norm": float(final_epoch["parameter_l2_norm"]),
        "last_batch_gradient_l2_norm": float(
            final_epoch["last_batch_gradient_l2_norm"]
        ),
        "train_pooled_separation": float(
            final_epoch["clean_train_pooled_separation"]
        ),
        "validation_pooled_separation": float(
            final_epoch["validation_pooled_separation"]
        ),
        "validation_nearest_train_centroid_accuracy": float(
            representation["validation_nearest_train_centroid_accuracy"]
        ),
        "gaussian_noise_accuracy": float(
            robustness["gaussian_noise"]["accuracy"]
        ),
        "gaussian_blur_accuracy": float(
            robustness["gaussian_blur"]["accuracy"]
        ),
        "brightness_accuracy": float(robustness["brightness"]["accuracy"]),
        "median_first_learning_epoch": (
            float(np.median(learned_epochs)) if len(learned_epochs) else np.nan
        ),
        "mean_forgetting_count": float(events["forgetting_count"].mean()),
        "forgotten_at_least_once_fraction": float(
            (events["forgetting_count"] > 0).mean()
        ),
        "never_learned_fraction": float(events["never_learned"].mean()),
        "forgetting_margin_spearman": safe_spearman(
            events["forgetting_count"], final_margin
        ),
        "forgetting_confidence_spearman": safe_spearman(
            events["forgetting_count"], final_confidence
        ),
        "forgetting_centroid_distance_spearman": safe_spearman(
            events["forgetting_count"], centroid_distance
        ),
        "split_fingerprint": metadata["split_fingerprint"],
        "wall_time_sec": float(completion["wall_time_sec"]),
    }

    class_rows = per_class_learning_summary(
        correct,
        targets,
        epoch_numbers=np.arange(1, correct.shape[0] + 1),
    )
    for row in class_rows:
        row.update(
            {
                "config": completion["config"],
                "seed": int(completion["seed"]),
                "class_name": CIFAR10_CLASSES[row["class_id"]],
            }
        )

    ranking = np.lexsort((final_margin, -events["forgetting_count"]))
    most_forgotten = []
    for position in ranking[:100]:
        most_forgotten.append(
            {
                "config": completion["config"],
                "seed": int(completion["seed"]),
                "example_id": int(example_ids[position]),
                "class_id": int(targets[position]),
                "class_name": CIFAR10_CLASSES[int(targets[position])],
                "first_learning_epoch": int(
                    events["first_learning_epoch"][position]
                ),
                "forgetting_count": int(events["forgetting_count"][position]),
                "final_margin": float(final_margin[position]),
                "final_confidence": float(final_confidence[position]),
                "centroid_distance": float(centroid_distance[position]),
            }
        )
    return run_row, class_rows, most_forgotten, epoch_log


def summarize_conditions(run_summary):
    metric_columns = [
        column
        for column in run_summary.columns
        if column not in {"config", "seed", "epochs", "split_fingerprint"}
        and np.issubdtype(run_summary[column].dtype, np.number)
    ]
    rows = []
    for config, condition in run_summary.groupby("config"):
        for metric in metric_columns:
            values = condition[metric].dropna().to_numpy()
            rows.append(
                {
                    "config": config,
                    "metric": metric,
                    "n_seeds": len(values),
                    "mean": float(values.mean()) if len(values) else np.nan,
                    "sd": (
                        float(values.std(ddof=1)) if len(values) > 1 else np.nan
                    ),
                    "ci95_half_width": ci95_half_width(values),
                }
            )
    return pd.DataFrame(rows)


def paired_comparisons(run_summary):
    rows = []
    for metric in COMPARISON_METRICS:
        baseline = run_summary[run_summary["config"] == "baseline"][
            ["seed", metric]
        ].rename(columns={metric: "baseline"})
        metric_rows = []
        for condition_name in PRIMARY_CONDITIONS[1:]:
            treatment = run_summary[run_summary["config"] == condition_name][
                ["seed", metric]
            ].rename(columns={metric: "treatment"})
            paired = baseline.merge(treatment, on="seed", validate="one_to_one")
            differences = paired["treatment"] - paired["baseline"]
            test = stats.ttest_rel(
                paired["treatment"],
                paired["baseline"],
            )
            metric_rows.append(
                {
                    "metric": metric,
                    "config": condition_name,
                    "n_pairs": len(paired),
                    "mean_difference": float(differences.mean()),
                    "difference_sd": (
                        float(differences.std(ddof=1))
                        if len(differences) > 1
                        else np.nan
                    ),
                    "ci95_half_width": ci95_half_width(differences),
                    "p_value_raw": float(test.pvalue),
                }
            )
        adjusted = holm_adjust([row["p_value_raw"] for row in metric_rows])
        for row, adjusted_p in zip(metric_rows, adjusted):
            row["p_value_holm"] = float(adjusted_p)
            row["significant_holm_0.05"] = bool(adjusted_p < 0.05)
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        default="results/learning_dynamics_v1",
    )
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    expected = {
        f"{condition}_seed{seed}"
        for condition in PRIMARY_CONDITIONS
        for seed in PRIMARY_SEEDS
    }
    completed = {
        path.parent.name
        for path in results_dir.glob("*_seed*/complete.json")
        if json.loads(path.read_text()).get("test_evaluated") is True
        and json.loads(path.read_text()).get("epochs") == 30
    }
    missing = sorted(expected - completed)
    if args.require_complete and missing:
        raise SystemExit(f"study is incomplete; missing {', '.join(missing)}")
    if not completed:
        raise SystemExit(f"no completed 30-epoch test-evaluated runs in {results_dir}")

    run_rows = []
    class_rows = []
    forgotten_rows = []
    epoch_logs = []
    for run_name in sorted(completed):
        run_row, run_classes, most_forgotten, epoch_log = analyze_run(
            results_dir / run_name
        )
        run_rows.append(run_row)
        class_rows.extend(run_classes)
        forgotten_rows.extend(most_forgotten)
        epoch_logs.append(epoch_log)

    run_summary = pd.DataFrame(run_rows).sort_values(["config", "seed"])
    fingerprints = run_summary["split_fingerprint"].unique()
    if len(fingerprints) != 1:
        raise ValueError(f"runs used different data splits: {fingerprints}")

    combined_log = pd.concat(epoch_logs, ignore_index=True).sort_values(
        ["config", "seed", "epoch"]
    )
    run_summary.to_csv(results_dir / "run_summary.csv", index=False)
    summarize_conditions(run_summary).to_csv(
        results_dir / "condition_summary.csv", index=False
    )
    paired_comparisons(run_summary).to_csv(
        results_dir / "paired_comparisons.csv", index=False
    )
    pd.DataFrame(class_rows).to_csv(
        results_dir / "per_class_learning.csv", index=False
    )
    pd.DataFrame(forgotten_rows).to_csv(
        results_dir / "most_forgotten.csv", index=False
    )
    combined_log.to_csv(results_dir / "epoch_log.csv", index=False)
    (results_dir / "study_status.json").write_text(
        json.dumps(
            {
                "completed_runs": len(completed),
                "expected_runs": len(expected),
                "missing_runs": missing,
                "split_fingerprint": fingerprints[0],
            },
            indent=2,
        )
    )
    print(
        f"aggregated {len(completed)}/{len(expected)} runs -> {results_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
