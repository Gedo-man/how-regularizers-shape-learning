"""Analyze the epoch-by-epoch CSV log across conditions and random seeds."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


LOG_COLUMNS = {
    "config",
    "seed",
    "epoch",
    "epochs",
    "train_acc",
    "test_acc",
    "generalization_gap",
    "metric_definition_version",
}


def final_rows_from_log(log: pd.DataFrame) -> pd.DataFrame:
    """Validate complete runs and return one final-epoch row per run."""
    missing = sorted(LOG_COLUMNS - set(log.columns))
    if missing:
        raise ValueError(f"training log is missing columns: {missing}")
    if log.empty:
        return pd.DataFrame()

    duplicate_rows = log[log.duplicated(["config", "seed", "epoch"], keep=False)]
    if not duplicate_rows.empty:
        keys = sorted(
            set(
                zip(
                    duplicate_rows["config"],
                    duplicate_rows["seed"],
                    duplicate_rows["epoch"],
                )
            )
        )
        raise ValueError(f"duplicate epoch rows in training log: {keys}")

    expected_epoch_counts = sorted(log["epochs"].astype(int).unique().tolist())
    if len(expected_epoch_counts) != 1:
        raise ValueError(f"mixed epoch counts in one result set: {expected_epoch_counts}")
    expected_epochs = expected_epoch_counts[0]
    expected_sequence = list(range(1, expected_epochs + 1))

    incomplete = {}
    for (config, seed), run in log.groupby(["config", "seed"]):
        observed = sorted(run["epoch"].astype(int).tolist())
        if observed != expected_sequence:
            incomplete[f"{config}/seed={int(seed)}"] = observed
    if incomplete:
        raise ValueError(f"incomplete training runs: {incomplete}")

    final = (
        log.sort_values(["config", "seed", "epoch"])
        .groupby(["config", "seed"], as_index=False)
        .tail(1)
        .copy()
    )
    return final.rename(
        columns={
            "test_acc": "final_test_acc",
            "train_acc": "final_train_acc",
        }
    )[
        [
            "config",
            "seed",
            "epochs",
            "metric_definition_version",
            "final_test_acc",
            "final_train_acc",
            "generalization_gap",
        ]
    ]


def load_results(results_dir: str) -> pd.DataFrame:
    log_path = Path(results_dir) / "training_log.csv"
    if log_path.exists():
        return final_rows_from_log(pd.read_csv(log_path))

    # Legacy JSON support keeps the earlier course demonstration inspectable.
    rows = []
    for path in Path(results_dir).glob("*.json"):
        with open(path) as f:
            r = json.load(f)
        rows.append({
            "config": r["config_name"],
            "seed": r["seed"],
            "epochs": r.get("epochs", len(r.get("history", []))),
            "metric_definition_version": r.get(
                "metric_definition_version", "legacy_online_train"
            ),
            "final_test_acc": r["final_test_acc"],
            "final_train_acc": r["final_train_acc"],
            "generalization_gap": r["generalization_gap"],
        })
    df = pd.DataFrame(rows)
    validate_result_set(df)
    return df


def validate_result_set(df: pd.DataFrame) -> None:
    """Reject result mixtures that make aggregate comparisons invalid."""
    if df.empty:
        return

    duplicates = df[df.duplicated(["config", "seed"], keep=False)]
    if not duplicates.empty:
        pairs = sorted(
            set(zip(duplicates["config"].tolist(), duplicates["seed"].tolist()))
        )
        raise ValueError(f"duplicate config/seed results: {pairs}")

    epochs = sorted(df["epochs"].unique().tolist())
    if len(epochs) != 1:
        raise ValueError(f"mixed epoch counts in one result set: {epochs}")

    metric_versions = sorted(df["metric_definition_version"].unique().tolist())
    if len(metric_versions) != 1:
        raise ValueError(
            f"mixed metric definitions in one result set: {metric_versions}"
        )

    seed_sets = {
        name: frozenset(group["seed"].tolist())
        for name, group in df.groupby("config")
    }
    if len(set(seed_sets.values())) > 1:
        formatted = {name: sorted(seeds) for name, seeds in seed_sets.items()}
        raise ValueError(f"configs do not share the same seed set: {formatted}")


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    def ci95(x):
        # Student-t interval is required for the small seed counts used here.
        n = len(x)
        if n < 2:
            return float("nan")
        se = np.std(x, ddof=1) / np.sqrt(n)
        critical_value = stats.t.ppf(0.975, df=n - 1)
        return critical_value * se

    summary = df.groupby("config").agg(
        n_seeds=("seed", "count"),
        mean_test_acc=("final_test_acc", "mean"),
        ci95_test_acc=("final_test_acc", ci95),
        mean_gen_gap=("generalization_gap", "mean"),
    ).reset_index()
    return summary.sort_values("mean_test_acc", ascending=False)


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values, preserving the input order."""
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p_values, np.nan)
    finite_indices = np.flatnonzero(np.isfinite(p_values))
    if not len(finite_indices):
        return adjusted

    finite_values = p_values[finite_indices]
    order = np.argsort(finite_values)
    sorted_values = finite_values[order]
    multipliers = len(sorted_values) - np.arange(len(sorted_values))
    sorted_adjusted = np.maximum.accumulate(sorted_values * multipliers)
    sorted_adjusted = np.clip(sorted_adjusted, 0.0, 1.0)

    original_finite_order = np.empty_like(order)
    original_finite_order[order] = np.arange(len(order))
    adjusted[finite_indices] = sorted_adjusted[original_finite_order]
    return adjusted


def compare_to_baseline(df: pd.DataFrame, baseline_name: str) -> pd.DataFrame:
    """
    Welch's t-test (unequal variance) comparing each config's test-acc
    distribution across seeds against the baseline's distribution. Raw
    p-values are corrected as one family with Holm-Bonferroni because
    testing several configs against one baseline inflates false positives.
    This is the difference between "the number is bigger" and "the
    improvement is unlikely to be explained by seed variance alone."
    Needs at least 2-3 seeds per config to mean anything — 1 seed
    gives you a point estimate with no variance to test against.
    """
    baseline_vals = df[df["config"] == baseline_name]["final_test_acc"].values
    if len(baseline_vals) < 2:
        print(f"WARNING: baseline '{baseline_name}' has {len(baseline_vals)} seed(s). "
              f"Significance testing needs >=2 per arm, ideally 3-5.")

    rows = []
    for name, group in df.groupby("config"):
        if name == baseline_name:
            continue
        vals = group["final_test_acc"].values
        if len(baseline_vals) >= 2 and len(vals) >= 2:
            t_stat, p_val = stats.ttest_ind(vals, baseline_vals, equal_var=False)
        else:
            t_stat, p_val = float("nan"), float("nan")
        rows.append({
            "config": name,
            "mean_diff_vs_baseline": (vals.mean() - baseline_vals.mean()
                                       if len(baseline_vals) else float("nan")),
            "t_stat": t_stat,
            "p_value_raw": p_val,
        })

    comparison = pd.DataFrame(rows)
    if comparison.empty:
        return comparison

    comparison["p_value_holm"] = holm_adjust(comparison["p_value_raw"].to_numpy())
    comparison["significant_raw_0.05"] = comparison["p_value_raw"] < 0.05
    comparison["significant_holm_0.05"] = comparison["p_value_holm"] < 0.05
    return comparison


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--baseline", default="baseline")
    args = parser.parse_args()

    df = load_results(args.results_dir)
    if df.empty:
        raise SystemExit(f"no results in {args.results_dir} — run run_ablation.py first")

    print("=== per-run results ===")
    print(df.to_string(index=False))

    print("\n=== summary: mean +/- Student-t 95% CI across seeds ===")
    summary = summarize(df)
    print(summary.to_string(index=False))

    print(
        f"\n=== significance vs '{args.baseline}' "
        "(Welch's t-test + Holm correction) ==="
    )
    comparison = compare_to_baseline(df, args.baseline)
    print(comparison.to_string(index=False))

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_dir / "run_summary.csv", index=False)
    summary.to_csv(results_dir / "summary.csv", index=False)
    comparison.to_csv(results_dir / "comparison.csv", index=False)
    print(
        f"\nsaved -> {results_dir / 'run_summary.csv'}, "
        f"{results_dir / 'summary.csv'}, {results_dir / 'comparison.csv'}"
    )


if __name__ == "__main__":
    main()
