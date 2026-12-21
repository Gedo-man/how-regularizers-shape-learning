#!/usr/bin/env python3
"""Reliability bins on the validation set, averaged over the five seeds.

Reads the saved validation logits of the five-seed study (not in Git, made by
src/train_dynamics.py) and writes reliability.csv next to the other results.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from analysis.calibration import calibration_metrics, probabilities_from_logits, reliability_bins

RESULTS = ROOT / "results" / "learning_dynamics_v1"


def main():
    summary = pd.read_csv(RESULTS / "run_summary.csv")
    rows = []
    for config, runs in summary.groupby("config", sort=False):
        frames, confidence, accuracy = [], [], []
        for run in runs.itertuples():
            saved = np.load(RESULTS / f"{config}_seed{run.seed}" / "validation_final.npz")
            metrics = calibration_metrics(saved["logits"], saved["targets"])
            assert abs(metrics["ece"] - run.validation_ece) < 1e-3, (config, run.seed)
            frames.append(pd.DataFrame(reliability_bins(
                probabilities_from_logits(saved["logits"]), saved["targets"])))
            confidence.append(metrics["mean_confidence"])
            accuracy.append(metrics["accuracy"])
        bins = pd.concat(frames)
        bins["confidence_sum"] = bins["count"] * bins["mean_confidence"].fillna(0)
        bins["correct_sum"] = bins["count"] * bins["accuracy"].fillna(0)
        total = bins.groupby("bin")[["count", "confidence_sum", "correct_sum"]].sum()
        for b, row in total[total["count"] > 0].iterrows():
            rows.append({
                "config": config, "bin": b, "count": int(row["count"]),
                "mean_confidence": round(row["confidence_sum"] / row["count"], 6),
                "accuracy": round(row["correct_sum"] / row["count"], 6),
            })
        print(f"{config:16s} mean confidence {np.mean(confidence):.4f}  accuracy {np.mean(accuracy):.4f}")
    pd.DataFrame(rows).to_csv(RESULTS / "reliability.csv", index=False)


if __name__ == "__main__":
    main()
