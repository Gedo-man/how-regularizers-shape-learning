"""Train one config/seed pair and append one readable CSV row per epoch."""
import argparse
import csv
import json
import os
import random
import time
from pathlib import Path
from typing import Callable

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn
import yaml

from model import build_model
from data import get_dataloaders


METRIC_DEFINITION = "clean_eval_v1"
LOG_FIELDS = [
    "config",
    "seed",
    "epoch",
    "epochs",
    "learning_rate",
    "optimization_train_acc",
    "optimization_train_loss",
    "train_acc",
    "train_loss",
    "test_acc",
    "test_loss",
    "generalization_gap",
    "elapsed_sec",
    "metric_definition_version",
]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def evaluate(model, loader, device):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss_sum += criterion(logits, y).item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += x.size(0)
    return correct / total, loss_sum / total


def remove_existing_run(log_path: Path, config_name: str, seed: int) -> None:
    """Remove a partial or stale run before starting it again."""
    if not log_path.exists():
        return

    with log_path.open(newline="") as source:
        reader = csv.DictReader(source)
        rows = [
            row
            for row in reader
            if not (row["config"] == config_name and int(row["seed"]) == seed)
        ]

    temporary = log_path.with_suffix(log_path.suffix + ".tmp")
    with temporary.open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=LOG_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(log_path)


def append_epoch(log_path: Path, row: dict) -> None:
    """Append and flush one epoch so progress survives an interrupted sweep."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists() or log_path.stat().st_size == 0
    with log_path.open("a", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=LOG_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        destination.flush()
        os.fsync(destination.fileno())


def train_one_run(
    config: dict,
    seed: int,
    device: str,
    epochs: int,
    data_dir: str,
    on_epoch: Callable[[dict], None] | None = None,
):
    set_seed(seed)

    model = build_model(config).to(device)
    train_loader, train_eval_loader, test_loader = get_dataloaders(
        config, data_dir, seed=seed
    )

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.get("lr", 0.1),
        momentum=0.9,
        weight_decay=config.get("weight_decay", 0.0),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=config.get("label_smoothing", 0.0))

    history = []
    for epoch in range(epochs):
        epoch_started = time.time()
        learning_rate = optimizer.param_groups[0]["lr"]
        model.train()
        train_correct, train_total, train_loss_sum = 0, 0, 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * x.size(0)
            train_correct += (logits.argmax(1) == y).sum().item()
            train_total += x.size(0)

        scheduler.step()
        optimization_train_acc = train_correct / train_total
        optimization_train_loss = train_loss_sum / train_total
        train_acc, train_loss = evaluate(model, train_eval_loader, device)
        test_acc, test_loss = evaluate(model, test_loader, device)

        history.append({
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train_acc": train_acc,
            "train_loss": train_loss,
            "test_acc": test_acc,
            "test_loss": test_loss,
            "optimization_train_acc": optimization_train_acc,
            "optimization_train_loss": optimization_train_loss,
            "epoch_time_sec": time.time() - epoch_started,
        })
        if on_epoch is not None:
            on_epoch(history[-1])
        print(
            f"  epoch {epoch + 1}/{epochs}"
            f"  opt_train_acc={optimization_train_acc:.4f}"
            f"  clean_train_acc={train_acc:.4f}"
            f"  test_acc={test_acc:.4f}"
        )

    return {
        "final_train_acc": history[-1]["train_acc"],
        "final_test_acc": history[-1]["test_acc"],
        "generalization_gap": history[-1]["train_acc"] - history[-1]["test_acc"],
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="path to a yaml config")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument(
        "--log-file",
        default="results/training_log.csv",
        help="append-only CSV used by analysis and the website",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="optional legacy JSON output; the CSV is the authoritative result",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  config={args.config}  seed={args.seed}")

    config_name = Path(args.config).stem
    log_path = Path(args.log_file)
    remove_existing_run(log_path, config_name, args.seed)

    t0 = time.time()

    def log_epoch(step: dict) -> None:
        append_epoch(
            log_path,
            {
                "config": config_name,
                "seed": args.seed,
                "epoch": step["epoch"] + 1,
                "epochs": args.epochs,
                "learning_rate": round(step["learning_rate"], 8),
                "optimization_train_acc": round(step["optimization_train_acc"], 6),
                "optimization_train_loss": round(step["optimization_train_loss"], 6),
                "train_acc": round(step["train_acc"], 6),
                "train_loss": round(step["train_loss"], 6),
                "test_acc": round(step["test_acc"], 6),
                "test_loss": round(step["test_loss"], 6),
                "generalization_gap": round(
                    step["train_acc"] - step["test_acc"],
                    6,
                ),
                "elapsed_sec": round(time.time() - t0, 2),
                "metric_definition_version": METRIC_DEFINITION,
            },
        )

    result = train_one_run(
        config,
        args.seed,
        device,
        args.epochs,
        args.data_dir,
        on_epoch=log_epoch,
    )
    result["config_name"] = config_name
    result["seed"] = args.seed
    result["epochs"] = args.epochs
    result["metric_definition_version"] = METRIC_DEFINITION
    result["wall_time_sec"] = time.time() - t0

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as destination:
            json.dump(result, destination, indent=2)
        print(f"legacy JSON -> {out_path}")

    print(f"log -> {log_path}  ({result['wall_time_sec']:.1f}s)")


if __name__ == "__main__":
    main()
