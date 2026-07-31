#!/usr/bin/env python3
"""Fit seed-0 coarse/fine probes at the frozen layers and checkpoints."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analysis.linear_probes import (
    coarse_targets,
    extract_layer_features,
    fit_linear_probe,
)
from analysis.representation_geometry import (
    nearest_centroid_accuracy,
    representation_geometry,
)
from data import DEFAULT_SPLIT_SEED, get_study_dataloaders
from model import build_model


CONDITIONS = ("baseline", "weight_decay", "label_smoothing", "dropout")
CHECKPOINTS = (0, 1, 5, 10, 20, 30)
LAYERS = ("stem", "layer1", "layer2", "layer3", "pooled")
LEGACY_MAX_ITER = 500


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        default="results/learning_dynamics_v1",
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-iter", type=int, default=2000)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    destination = results_dir / "representation_results.csv"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if destination.exists():
        existing = pd.read_csv(destination)
        for probe_name in ("coarse", "fine"):
            convergence_column = f"{probe_name}_converged"
            if convergence_column not in existing:
                existing[convergence_column] = (
                    existing[f"{probe_name}_iterations"] < LEGACY_MAX_ITER
                )
            max_iter_column = f"{probe_name}_max_iter"
            if max_iter_column not in existing:
                existing[max_iter_column] = existing.get(
                    "probe_max_iter", LEGACY_MAX_ITER
                )
        existing = existing.drop(columns=["probe_max_iter"], errors="ignore")
        rows = existing.to_dict("records")
    else:
        rows = []

    for condition in CONDITIONS:
        run_directory = results_dir / f"{condition}_seed{args.seed}"
        for epoch in CHECKPOINTS:
            completed_layers = {
                row["layer"]
                for row in rows
                if row["config"] == condition
                and int(row["seed"]) == args.seed
                and int(row["epoch"]) == epoch
                and bool(row["coarse_converged"])
                and bool(row["fine_converged"])
            }
            if completed_layers == set(LAYERS):
                print(f"skip probes: {condition} epoch={epoch}", flush=True)
                continue
            checkpoint_path = (
                run_directory / "checkpoints" / f"epoch_{epoch:02d}.pt"
            )
            if not checkpoint_path.exists():
                raise SystemExit(f"missing checkpoint: {checkpoint_path}")
            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=False,
            )
            config = dict(checkpoint["config"])
            analysis_config = dict(config)
            analysis_config["batch_size"] = 512
            loaders = get_study_dataloaders(
                analysis_config,
                data_dir=args.data_dir,
                seed=args.seed,
                split_seed=DEFAULT_SPLIT_SEED,
            )
            model = build_model(config).to(device)
            model.load_state_dict(checkpoint["model_state"])
            train = extract_layer_features(
                model,
                loaders.train_clean,
                device,
                layer_names=LAYERS,
            )
            validation = extract_layer_features(
                model,
                loaders.validation,
                device,
                layer_names=LAYERS,
            )

            train_coarse = coarse_targets(train["targets"])
            validation_coarse = coarse_targets(validation["targets"])
            for layer in LAYERS:
                previous = next(
                    (
                        row
                        for row in reversed(rows)
                        if row["config"] == condition
                        and int(row["seed"]) == args.seed
                        and int(row["epoch"]) == epoch
                        and row["layer"] == layer
                    ),
                    None,
                )
                train_features = train["features"][layer]
                validation_features = validation["features"][layer]
                geometry = representation_geometry(
                    train_features,
                    train["targets"],
                )
                row = dict(previous) if previous is not None else {}
                row.update(
                    {
                        "config": condition,
                        "seed": args.seed,
                        "epoch": epoch,
                        "layer": layer,
                        "dimensions": train_features.shape[1],
                        "separation_ratio": geometry["separation_ratio"],
                        "mean_centroid_cosine": geometry[
                            "mean_centroid_cosine"
                        ],
                        "validation_nearest_centroid_accuracy": (
                            nearest_centroid_accuracy(
                                train_features,
                                train["targets"],
                                validation_features,
                                validation["targets"],
                            )
                        ),
                    }
                )
                if not bool(row.get("fine_converged", False)):
                    fine_probe = fit_linear_probe(
                        train_features,
                        train["targets"],
                        validation_features,
                        validation["targets"],
                        max_iter=args.max_iter,
                    )
                    row.update(
                        {
                            "fine_train_accuracy": fine_probe["train_accuracy"],
                            "fine_validation_accuracy": fine_probe[
                                "evaluation_accuracy"
                            ],
                            "fine_iterations": fine_probe["iterations"],
                            "fine_converged": fine_probe["converged"],
                            "fine_max_iter": args.max_iter,
                        }
                    )
                if not bool(row.get("coarse_converged", False)):
                    coarse_probe = fit_linear_probe(
                        train_features,
                        train_coarse,
                        validation_features,
                        validation_coarse,
                        max_iter=args.max_iter,
                    )
                    row.update(
                        {
                            "coarse_train_accuracy": coarse_probe[
                                "train_accuracy"
                            ],
                            "coarse_validation_accuracy": coarse_probe[
                                "evaluation_accuracy"
                            ],
                            "coarse_iterations": coarse_probe["iterations"],
                            "coarse_converged": coarse_probe["converged"],
                            "coarse_max_iter": args.max_iter,
                        }
                    )
                rows.append(row)
            rows = (
                pd.DataFrame(rows)
                .drop_duplicates(
                    ["config", "seed", "epoch", "layer"],
                    keep="last",
                )
                .to_dict("records")
            )
            pd.DataFrame(rows).to_csv(destination, index=False)
            print(
                f"probes: {condition} epoch={epoch} "
                f"({len(rows)}/{len(CONDITIONS) * len(CHECKPOINTS) * len(LAYERS)})",
                flush=True,
            )
            del model, train, validation
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    result = pd.DataFrame(rows).drop_duplicates(
        ["config", "seed", "epoch", "layer"],
        keep="last",
    )
    expected = len(CONDITIONS) * len(CHECKPOINTS) * len(LAYERS)
    if len(result) != expected:
        raise RuntimeError(f"expected {expected} probe rows, got {len(result)}")
    failed = result[
        ~result["coarse_converged"].astype(bool)
        | ~result["fine_converged"].astype(bool)
    ]
    if not failed.empty:
        columns = ["config", "seed", "epoch", "layer"]
        raise RuntimeError(
            "linear probes did not converge:\n"
            + failed[columns].to_string(index=False)
        )
    print(f"representation results -> {destination}", flush=True)


if __name__ == "__main__":
    main()
