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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        default="results/learning_dynamics_v1",
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-iter", type=int, default=500)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    destination = results_dir / "representation_results.csv"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if destination.exists():
        rows = pd.read_csv(destination).to_dict("records")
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
                train_features = train["features"][layer]
                validation_features = validation["features"][layer]
                geometry = representation_geometry(
                    train_features,
                    train["targets"],
                )
                fine_probe = fit_linear_probe(
                    train_features,
                    train["targets"],
                    validation_features,
                    validation["targets"],
                    max_iter=args.max_iter,
                )
                coarse_probe = fit_linear_probe(
                    train_features,
                    train_coarse,
                    validation_features,
                    validation_coarse,
                    max_iter=args.max_iter,
                )
                rows.append(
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
                        "coarse_train_accuracy": coarse_probe["train_accuracy"],
                        "coarse_validation_accuracy": coarse_probe[
                            "evaluation_accuracy"
                        ],
                        "coarse_iterations": coarse_probe["iterations"],
                        "fine_train_accuracy": fine_probe["train_accuracy"],
                        "fine_validation_accuracy": fine_probe[
                            "evaluation_accuracy"
                        ],
                        "fine_iterations": fine_probe["iterations"],
                    }
                )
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
    print(f"representation results -> {destination}", flush=True)


if __name__ == "__main__":
    main()
