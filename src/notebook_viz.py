"""
Notebook helpers for plots, animations, and HTML-friendly outputs.

These functions are intentionally lightweight so they can be imported
directly inside Jupyter notebooks or reused later in a small analysis site.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable


def configure_matplotlib() -> str:
    """
    Point Matplotlib at a writable cache/config directory.
    This avoids warnings and broken imports in restricted environments.
    """
    mpl_dir = Path.cwd() / ".mplconfig"
    mpl_dir.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    return str(mpl_dir)


configure_matplotlib()
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML
from matplotlib.animation import FuncAnimation


def load_history_frame(results_dir: str | Path) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(results_dir).glob("*.json")):
        with open(path) as f:
            result = json.load(f)
        for step in result.get("history", []):
            rows.append(
                {
                    "config": result["config_name"],
                    "seed": result["seed"],
                    "epoch": step["epoch"] + 1,
                    "train_acc": step["train_acc"],
                    "test_acc": step["test_acc"],
                    "train_loss": step["train_loss"],
                    "test_loss": step["test_loss"],
                }
            )
    return pd.DataFrame(rows)


def plot_run_history(history_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history_df["epoch"], history_df["train_acc"], marker="o", label="train_acc")
    axes[0].plot(history_df["epoch"], history_df["test_acc"], marker="o", label="test_acc")
    axes[0].set_title("Accuracy by epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(history_df["epoch"], history_df["train_loss"], marker="o", label="train_loss")
    axes[1].plot(history_df["epoch"], history_df["test_loss"], marker="o", label="test_loss")
    axes[1].set_title("Loss by epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-entropy loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    return fig, axes


def plot_summary_bars(summary_df: pd.DataFrame):
    ordered = summary_df.sort_values("mean_test_acc", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(
        ordered["config"],
        ordered["mean_test_acc"],
        yerr=ordered["ci95_test_acc"],
        capsize=6,
    )
    ax.set_title("Mean test accuracy by config")
    ax.set_xlabel("Config")
    ax.set_ylabel("Accuracy")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=20)
    plt.tight_layout()
    return fig, ax


def plot_generalization_gap(summary_df: pd.DataFrame):
    ordered = summary_df.sort_values("mean_gen_gap", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(ordered["config"], ordered["mean_gen_gap"])
    ax.set_title("Mean generalization gap by config")
    ax.set_xlabel("Config")
    ax.set_ylabel("Train accuracy - test accuracy")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=20)
    plt.tight_layout()
    return fig, ax


def animate_test_accuracy(history_df: pd.DataFrame) -> HTML:
    series = []
    for (config, seed), group in history_df.groupby(["config", "seed"]):
        g = group.sort_values("epoch")
        series.append((f"{config} | seed={seed}", g["epoch"].to_numpy(), g["test_acc"].to_numpy()))

    if not series:
        raise ValueError("No history rows available for animation.")

    max_epoch = int(history_df["epoch"].max())
    ymin = max(0.0, float(history_df["test_acc"].min()) - 0.05)
    ymax = min(1.0, float(history_df["test_acc"].max()) + 0.05)

    fig, ax = plt.subplots(figsize=(10, 6))
    lines = []
    for label, _, _ in series:
        line, = ax.plot([], [], marker="o", linewidth=2, alpha=0.8, label=label)
        lines.append(line)

    ax.set_xlim(1, max_epoch)
    ax.set_ylim(ymin, ymax)
    ax.set_title("Epoch-by-epoch test accuracy reveal")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test accuracy")
    ax.grid(alpha=0.3)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")

    def update(frame):
        epoch_now = frame + 1
        for line, (_, epochs, values) in zip(lines, series):
            mask = epochs <= epoch_now
            line.set_data(epochs[mask], values[mask])
        ax.set_title(f"Epoch-by-epoch test accuracy reveal: epoch {epoch_now}")
        return lines

    anim = FuncAnimation(fig, update, frames=max_epoch, interval=700, blit=False, repeat=True)
    plt.close(fig)
    return HTML(anim.to_jshtml())


def cross_entropy_for_true_class(p_true: np.ndarray) -> np.ndarray:
    clipped = np.clip(p_true, 1e-9, 1.0)
    return -np.log(clipped)


def plot_cross_entropy_curve():
    p_true = np.linspace(0.001, 0.999, 300)
    loss = cross_entropy_for_true_class(p_true)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(p_true, loss, linewidth=2)
    ax.set_title("Cross-entropy loss for the true class")
    ax.set_xlabel("Predicted probability assigned to the true class")
    ax.set_ylabel("Loss = -log(p_true)")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig, ax


def animate_cross_entropy_descent(probabilities: Iterable[float] | None = None) -> HTML:
    if probabilities is None:
        probabilities = np.linspace(0.08, 0.95, 24)
    probs = np.array(list(probabilities), dtype=float)
    losses = cross_entropy_for_true_class(probs)

    x = np.linspace(0.001, 0.999, 300)
    y = cross_entropy_for_true_class(x)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, y, linewidth=2, label="L = -log(p_true)")
    point, = ax.plot([], [], "o", markersize=10, label="model state")
    text = ax.text(0.03, 0.93, "", transform=ax.transAxes, va="top")
    ax.set_title("Why better true-class probability lowers loss")
    ax.set_xlabel("Predicted probability assigned to the true class")
    ax.set_ylabel("Cross-entropy loss")
    ax.grid(alpha=0.3)
    ax.legend()

    def update(frame):
        point.set_data([probs[frame]], [losses[frame]])
        text.set_text(
            f"step={frame + 1}\n"
            f"p_true={probs[frame]:.3f}\n"
            f"loss={losses[frame]:.3f}"
        )
        return point, text

    anim = FuncAnimation(fig, update, frames=len(probs), interval=500, blit=False, repeat=True)
    plt.close(fig)
    return HTML(anim.to_jshtml())


def smoothed_target_distribution(num_classes: int, epsilon: float, true_class: int = 0) -> np.ndarray:
    target = np.full(num_classes, epsilon / num_classes, dtype=float)
    target[true_class] += 1.0 - epsilon
    return target


def animate_label_smoothing(num_classes: int = 10, true_class: int = 0) -> HTML:
    eps_values = np.linspace(0.0, 0.3, 16)
    xs = np.arange(num_classes)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(xs, np.zeros(num_classes))
    text = ax.text(0.02, 0.94, "", transform=ax.transAxes, va="top")
    ax.set_ylim(0, 1.05)
    ax.set_title("Label smoothing target distribution")
    ax.set_xlabel("Class index")
    ax.set_ylabel("Target probability")
    ax.grid(axis="y", alpha=0.3)

    def update(frame):
        epsilon = float(eps_values[frame])
        target = smoothed_target_distribution(num_classes, epsilon, true_class=true_class)
        for bar, value in zip(bars, target):
            bar.set_height(value)
            bar.set_alpha(1.0 if value == target.max() else 0.65)
        text.set_text(
            f"epsilon={epsilon:.2f}\n"
            f"true class target={target[true_class]:.3f}\n"
            f"other class target={target[(true_class + 1) % num_classes]:.3f}"
        )
        return tuple(bars) + (text,)

    anim = FuncAnimation(fig, update, frames=len(eps_values), interval=600, blit=False, repeat=True)
    plt.close(fig)
    return HTML(anim.to_jshtml())
