"""Train one frozen v2 condition while recording how learning unfolds."""

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn
import yaml

from analysis.calibration import calibration_metrics
from analysis.representation_geometry import (
    distance_to_class_centroid,
    nearest_centroid_accuracy,
    representation_geometry,
)
from analysis.robustness import apply_corruption
from data import (
    DEFAULT_SPLIT_SEED,
    get_study_dataloaders,
    get_study_test_loader,
)
from instrumentation import (
    CheckpointManager,
    ExampleTracker,
    gradient_l2_norm,
    parameter_l2_norm,
    save_prediction_snapshot,
)
from instrumentation.example_tracker import true_class_margin
from model import build_model


METRIC_DEFINITION = "learning_dynamics_v1"
CHECKPOINT_EPOCHS = (0, 1, 5, 10, 20, 30)
LOG_FIELDS = [
    "config",
    "seed",
    "epoch",
    "epochs",
    "learning_rate",
    "optimization_train_acc",
    "optimization_train_loss",
    "clean_train_acc",
    "clean_train_loss",
    "validation_acc",
    "validation_loss",
    "generalization_gap",
    "validation_mean_margin",
    "validation_mean_confidence",
    "validation_nll",
    "validation_brier",
    "validation_ece",
    "parameter_l2_norm",
    "last_batch_gradient_l2_norm",
    "validation_pooled_mean",
    "validation_pooled_variance",
    "clean_train_pooled_separation",
    "validation_pooled_separation",
    "validation_mean_centroid_cosine",
    "epoch_time_sec",
    "elapsed_sec",
    "metric_definition_version",
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def _atomic_json(path, payload):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w") as output:
        json.dump(payload, output, indent=2)
    temporary.replace(destination)


def _append_csv(path, row):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_header = not destination.exists() or destination.stat().st_size == 0
    with destination.open("a", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=LOG_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        output.flush()
        os.fsync(output.fileno())


def _git_commit(project_root):
    command = [
        "git",
        f"--git-dir={project_root / '.public-git'}",
        f"--work-tree={project_root}",
        "rev-parse",
        "HEAD",
    ]
    try:
        return subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metadata(
    *,
    project_root,
    config,
    config_name,
    seed,
    epochs,
    split,
    device,
    analysis_plan,
):
    return {
        "metric_definition_version": METRIC_DEFINITION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config_name": config_name,
        "config": config,
        "seed": seed,
        "epochs": epochs,
        "split_seed": split.seed,
        "split_fingerprint": split.fingerprint,
        "train_examples": len(split.train_ids),
        "validation_examples": len(split.validation_ids),
        "analysis_plan": str(analysis_plan),
        "analysis_plan_sha256": _file_sha256(analysis_plan),
        "git_commit": _git_commit(project_root),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": str(device),
        "cuda_device": (
            torch.cuda.get_device_name(device)
            if torch.device(device).type == "cuda"
            else None
        ),
        "checkpoint_epochs": list(CHECKPOINT_EPOCHS),
    }


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    correct = 0
    total = 0
    loss_sum = 0.0
    final_gradient_norm = np.nan

    for images, targets, _ in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        final_gradient_norm = gradient_l2_norm(model)
        optimizer.step()

        loss_sum += loss.item() * len(images)
        correct += (logits.argmax(dim=1) == targets).sum().item()
        total += len(images)

    return {
        "accuracy": correct / total,
        "loss": loss_sum / total,
        "last_batch_gradient_l2_norm": final_gradient_norm,
    }


@torch.inference_mode()
def evaluate_detailed(
    model,
    loader,
    device,
    *,
    tracker=None,
    tracker_epoch=None,
    collect_logits=False,
    collect_pooled=False,
):
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total = 0
    correct = 0
    loss_sum = 0.0
    margin_sum = 0.0
    confidence_sum = 0.0
    pooled_sum = 0.0
    pooled_square_sum = 0.0
    pooled_count = 0
    all_ids = []
    all_targets = []
    all_logits = []
    all_pooled = []
    class_counts = np.zeros(10, dtype=np.int64)
    class_sums = None
    class_square_sums = np.zeros(10, dtype=np.float64)

    for images, targets, ids in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits, features = model.forward_with_features(images)
        probabilities = torch.softmax(logits, dim=1)
        confidence, prediction = probabilities.max(dim=1)
        margins = true_class_margin(logits, targets)
        pooled = features["pooled"]
        pooled_numpy = pooled.detach().cpu().double().numpy()
        targets_numpy = targets.cpu().numpy()
        if class_sums is None:
            class_sums = np.zeros((10, pooled_numpy.shape[1]), dtype=np.float64)
        for class_id in np.unique(targets_numpy):
            selected = targets_numpy == class_id
            class_values = pooled_numpy[selected]
            class_counts[class_id] += len(class_values)
            class_sums[class_id] += class_values.sum(axis=0)
            class_square_sums[class_id] += np.square(class_values).sum()

        loss_sum += criterion(logits, targets).item()
        correct += (prediction == targets).sum().item()
        total += len(images)
        margin_sum += margins.sum().item()
        confidence_sum += confidence.sum().item()
        pooled_sum += pooled.sum().item()
        pooled_square_sum += pooled.double().square().sum().item()
        pooled_count += pooled.numel()

        if tracker is not None:
            tracker.record(tracker_epoch, ids, targets, logits)
        if collect_logits:
            all_ids.append(ids.numpy())
            all_targets.append(targets.cpu().numpy())
            all_logits.append(logits.cpu().numpy())
        if collect_pooled:
            all_pooled.append(pooled_numpy.astype(np.float32))

    present = class_counts > 0
    centroids = class_sums[present] / class_counts[present, None]
    global_mean = class_sums.sum(axis=0) / class_counts.sum()
    within_trace = (
        class_square_sums[present]
        - class_counts[present] * np.square(centroids).sum(axis=1)
    ).sum()
    between_trace = (
        class_counts[present]
        * np.square(centroids - global_mean).sum(axis=1)
    ).sum()
    normalized_centroids = centroids / np.clip(
        np.linalg.norm(centroids, axis=1, keepdims=True),
        1e-12,
        None,
    )
    centroid_cosines = normalized_centroids @ normalized_centroids.T
    off_diagonal = centroid_cosines[
        ~np.eye(len(normalized_centroids), dtype=bool)
    ]

    result = {
        "accuracy": correct / total,
        "loss": loss_sum / total,
        "mean_margin": margin_sum / total,
        "mean_confidence": confidence_sum / total,
        "pooled_mean": pooled_sum / pooled_count,
        "pooled_variance": (
            pooled_square_sum / pooled_count - (pooled_sum / pooled_count) ** 2
        ),
        "pooled_within_scatter_trace": float(within_trace),
        "pooled_between_scatter_trace": float(between_trace),
        "pooled_separation_ratio": float(
            between_trace / max(within_trace, 1e-12)
        ),
        "mean_centroid_cosine": float(off_diagonal.mean()),
    }
    if collect_logits:
        result["example_ids"] = np.concatenate(all_ids)
        result["targets"] = np.concatenate(all_targets)
        result["logits"] = np.concatenate(all_logits)
        result.update(calibration_metrics(result["logits"], result["targets"]))
    if collect_pooled:
        result["pooled_features"] = np.concatenate(all_pooled)
    return result


@torch.inference_mode()
def evaluate_corruptions(model, loader, device):
    model.eval()
    results = {}
    for corruption in ("gaussian_noise", "gaussian_blur", "brightness"):
        correct = 0
        total = 0
        for batch_index, (images, targets, _) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            corrupted = apply_corruption(
                images,
                corruption,
                seed=20_260_731 + batch_index,
            )
            prediction = model(corrupted).argmax(dim=1)
            correct += (prediction == targets).sum().item()
            total += len(images)
        results[corruption] = {
            "accuracy": correct / total,
            "examples": total,
        }
    return results


def train_learning_dynamics(
    config,
    *,
    config_name,
    seed,
    epochs,
    data_dir,
    results_dir,
    device,
    split_seed=DEFAULT_SPLIT_SEED,
    save_checkpoints=False,
    evaluate_test=False,
    analysis_plan="experiments/regularization/analysis_plan.md",
):
    if evaluate_test and epochs != 30:
        raise ValueError("the frozen plan permits test evaluation only at epoch 30")

    project_root = Path(__file__).resolve().parents[1]
    analysis_plan = (project_root / analysis_plan).resolve()
    if not analysis_plan.exists():
        raise FileNotFoundError(
            "test-independent analysis plan must exist before training: "
            f"{analysis_plan}"
        )

    run_directory = Path(results_dir) / f"{config_name}_seed{seed}"
    completion_path = run_directory / "complete.json"
    if completion_path.exists():
        raise FileExistsError(f"completed run already exists: {run_directory}")
    if run_directory.exists() and any(run_directory.iterdir()):
        raise FileExistsError(
            f"partial run exists and will not be overwritten: {run_directory}"
        )
    run_directory.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    started = time.time()
    loaders = get_study_dataloaders(
        config,
        data_dir=data_dir,
        seed=seed,
        split_seed=split_seed,
    )
    model = build_model(config).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.get("lr", 0.1),
        momentum=0.9,
        weight_decay=config.get("weight_decay", 0.0),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )
    criterion = nn.CrossEntropyLoss(
        label_smoothing=config.get("label_smoothing", 0.0)
    )

    clean_targets = np.asarray(
        loaders.train_clean.dataset.dataset.targets, dtype=np.int8
    )[loaders.split.train_ids]
    tracker = ExampleTracker(loaders.split.train_ids, clean_targets, epochs)
    checkpoint_manager = CheckpointManager(
        run_directory / "checkpoints",
        epochs=CHECKPOINT_EPOCHS,
        enabled=save_checkpoints,
    )
    checkpoint_manager.save(
        0,
        model,
        config=config,
        seed=seed,
        split_fingerprint=loaders.split.fingerprint,
    )
    metadata = _metadata(
        project_root=project_root,
        config=config,
        config_name=config_name,
        seed=seed,
        epochs=epochs,
        split=loaders.split,
        device=device,
        analysis_plan=analysis_plan,
    )
    _atomic_json(run_directory / "metadata.json", metadata)

    final_clean_train = None
    final_validation = None
    for epoch_index in range(epochs):
        epoch_started = time.time()
        learning_rate = optimizer.param_groups[0]["lr"]
        optimization = train_epoch(
            model, loaders.train, optimizer, criterion, device
        )
        scheduler.step()
        clean_train = evaluate_detailed(
            model,
            loaders.train_clean,
            device,
            tracker=tracker,
            tracker_epoch=epoch_index,
            collect_pooled=epoch_index == epochs - 1,
        )
        tracker.assert_epoch_complete(epoch_index)
        validation = evaluate_detailed(
            model,
            loaders.validation,
            device,
            collect_logits=True,
            collect_pooled=epoch_index == epochs - 1,
        )
        final_clean_train = clean_train
        final_validation = validation
        epoch_number = epoch_index + 1
        checkpoint_manager.save(
            epoch_number,
            model,
            config=config,
            seed=seed,
            split_fingerprint=loaders.split.fingerprint,
        )

        row = {
            "config": config_name,
            "seed": seed,
            "epoch": epoch_number,
            "epochs": epochs,
            "learning_rate": round(learning_rate, 10),
            "optimization_train_acc": round(optimization["accuracy"], 8),
            "optimization_train_loss": round(optimization["loss"], 8),
            "clean_train_acc": round(clean_train["accuracy"], 8),
            "clean_train_loss": round(clean_train["loss"], 8),
            "validation_acc": round(validation["accuracy"], 8),
            "validation_loss": round(validation["loss"], 8),
            "generalization_gap": round(
                clean_train["accuracy"] - validation["accuracy"], 8
            ),
            "validation_mean_margin": round(validation["mean_margin"], 8),
            "validation_mean_confidence": round(
                validation["mean_confidence"], 8
            ),
            "validation_nll": round(validation["nll"], 8),
            "validation_brier": round(validation["brier"], 8),
            "validation_ece": round(validation["ece"], 8),
            "parameter_l2_norm": round(parameter_l2_norm(model), 8),
            "last_batch_gradient_l2_norm": round(
                optimization["last_batch_gradient_l2_norm"], 8
            ),
            "validation_pooled_mean": round(validation["pooled_mean"], 8),
            "validation_pooled_variance": round(
                validation["pooled_variance"], 8
            ),
            "clean_train_pooled_separation": round(
                clean_train["pooled_separation_ratio"], 8
            ),
            "validation_pooled_separation": round(
                validation["pooled_separation_ratio"], 8
            ),
            "validation_mean_centroid_cosine": round(
                validation["mean_centroid_cosine"], 8
            ),
            "epoch_time_sec": round(time.time() - epoch_started, 3),
            "elapsed_sec": round(time.time() - started, 3),
            "metric_definition_version": METRIC_DEFINITION,
        }
        _append_csv(run_directory / "epoch_log.csv", row)
        tracker.save(
            run_directory / "train_examples.npz",
            completed_epochs=epoch_number,
        )
        print(
            f"{config_name} seed={seed} epoch={epoch_number}/{epochs}"
            f" train={clean_train['accuracy']:.4f}"
            f" val={validation['accuracy']:.4f}"
            f" ece={validation['ece']:.4f}"
            f" margin={validation['mean_margin']:.3f}"
            f" time={row['epoch_time_sec']:.1f}s",
            flush=True,
        )

    save_prediction_snapshot(
        run_directory / "validation_final.npz",
        final_validation["example_ids"],
        final_validation["targets"],
        final_validation["logits"],
    )
    final_train_geometry = representation_geometry(
        final_clean_train["pooled_features"],
        clean_targets,
    )
    final_validation_geometry = representation_geometry(
        final_validation["pooled_features"],
        final_validation["targets"],
    )
    centroid_distance = distance_to_class_centroid(
        final_clean_train["pooled_features"],
        clean_targets,
    )
    with (run_directory / "train_final_geometry.npz.tmp").open("wb") as output:
        np.savez_compressed(
            output,
            example_ids=loaders.split.train_ids,
            targets=clean_targets,
            centroid_distance=centroid_distance.astype(np.float16),
        )
    (run_directory / "train_final_geometry.npz.tmp").replace(
        run_directory / "train_final_geometry.npz"
    )
    _atomic_json(
        run_directory / "final_representation.json",
        {
            "train": {
                key: value
                for key, value in final_train_geometry.items()
                if np.isscalar(value)
            },
            "validation": {
                key: value
                for key, value in final_validation_geometry.items()
                if np.isscalar(value)
            },
            "validation_nearest_train_centroid_accuracy": (
                nearest_centroid_accuracy(
                    final_clean_train["pooled_features"],
                    clean_targets,
                    final_validation["pooled_features"],
                    final_validation["targets"],
                )
            ),
        },
    )

    test_metrics = None
    robustness = None
    if evaluate_test:
        test_loader = get_study_test_loader(
            config,
            data_dir=data_dir,
            seed=seed,
        )
        test_metrics = evaluate_detailed(
            model,
            test_loader,
            device,
            collect_logits=True,
        )
        save_prediction_snapshot(
            run_directory / "test_final.npz",
            test_metrics["example_ids"],
            test_metrics["targets"],
            test_metrics["logits"],
        )
        robustness = evaluate_corruptions(model, test_loader, device)
        _atomic_json(run_directory / "robustness.json", robustness)

    completion = {
        "config": config_name,
        "seed": seed,
        "epochs": epochs,
        "test_evaluated": evaluate_test,
        "final_validation_accuracy": final_validation["accuracy"],
        "final_validation_nll": final_validation["nll"],
        "final_validation_ece": final_validation["ece"],
        "final_test_accuracy": (
            test_metrics["accuracy"] if test_metrics is not None else None
        ),
        "robustness": robustness,
        "wall_time_sec": time.time() - started,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "metric_definition_version": METRIC_DEFINITION,
    }
    _atomic_json(completion_path, completion)
    return completion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument(
        "--results-dir",
        default="results/learning_dynamics_v1",
    )
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument(
        "--analysis-plan",
        default="experiments/regularization/analysis_plan.md",
    )
    args = parser.parse_args()

    with Path(args.config).open() as source:
        config = yaml.safe_load(source)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    result = train_learning_dynamics(
        config,
        config_name=Path(args.config).stem,
        seed=args.seed,
        epochs=args.epochs,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        device=device,
        split_seed=args.split_seed,
        save_checkpoints=args.save_checkpoints,
        evaluate_test=args.evaluate_test,
        analysis_plan=args.analysis_plan,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
