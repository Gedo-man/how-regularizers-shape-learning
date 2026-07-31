#!/usr/bin/env python3
"""Build the learning-dynamics report from real full or smoke-run artifacts."""

import argparse
import html
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
from torchvision import datasets

from data import CIFAR10_CLASSES


COLORS = {
    "baseline": "#163f4c",
    "weight_decay": "#d79a20",
    "label_smoothing": "#198c82",
    "dropout": "#d95f43",
}
LABELS = {
    "baseline": "Baseline",
    "weight_decay": "Weight decay",
    "label_smoothing": "Label smoothing",
    "dropout": "Dropout",
}


def label(name):
    return LABELS.get(name, name.replace("_", " ").title())


def load_inputs(results_dir, smoke_dir):
    run_summary_path = results_dir / "run_summary.csv"
    epoch_log_path = results_dir / "epoch_log.csv"
    if run_summary_path.exists() and epoch_log_path.exists():
        status = json.loads((results_dir / "study_status.json").read_text())
        return {
            "mode": "complete" if not status["missing_runs"] else "partial",
            "run_summary": pd.read_csv(run_summary_path),
            "epoch_log": pd.read_csv(epoch_log_path),
            "status": status,
        }

    candidates = sorted(
        smoke_dir.glob("*_seed*/complete.json"),
        key=lambda path: path.stat().st_mtime,
    )
    if not candidates:
        raise SystemExit(
            f"no aggregate results in {results_dir} and no smoke run in {smoke_dir}"
        )
    completion_path = candidates[-1]
    completion = json.loads(completion_path.read_text())
    epoch_log = pd.read_csv(completion_path.parent / "epoch_log.csv")
    final = epoch_log.sort_values("epoch").iloc[-1]
    run_summary = pd.DataFrame(
        [
            {
                "config": completion["config"],
                "seed": completion["seed"],
                "validation_accuracy": final["validation_acc"],
                "validation_nll": final["validation_nll"],
                "validation_ece": final["validation_ece"],
                "parameter_l2_norm": final["parameter_l2_norm"],
                "train_pooled_separation": final.get(
                    "clean_train_pooled_separation", np.nan
                ),
                "median_first_learning_epoch": np.nan,
                "mean_forgetting_count": np.nan,
                "never_learned_fraction": np.nan,
            }
        ]
    )
    return {
        "mode": "smoke",
        "run_summary": run_summary,
        "epoch_log": epoch_log,
        "status": {
            "completed_runs": 0,
            "expected_runs": 20,
            "missing_runs": ["full study not yet aggregated"],
        },
    }


def save_trajectories(log, path):
    grouped = (
        log.groupby(["config", "epoch"])
        .agg(
            validation_mean=("validation_acc", "mean"),
            validation_min=("validation_acc", "min"),
            validation_max=("validation_acc", "max"),
            train_mean=("clean_train_acc", "mean"),
        )
        .reset_index()
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for config, values in grouped.groupby("config"):
        values = values.sort_values("epoch")
        color = COLORS.get(config, "#66747a")
        axes[0].plot(
            values["epoch"],
            values["validation_mean"] * 100,
            color=color,
            linewidth=2.5,
            label=label(config),
        )
        axes[0].fill_between(
            values["epoch"],
            values["validation_min"] * 100,
            values["validation_max"] * 100,
            color=color,
            alpha=0.13,
        )
        axes[1].plot(
            values["epoch"],
            values["train_mean"] * 100,
            color=color,
            linewidth=2.5,
            label=label(config),
        )
    axes[0].set(title="Validation trajectory", ylabel="Accuracy (%)")
    axes[1].set(title="Clean-train trajectory", ylabel="Accuracy (%)")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.2)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_mechanism_plot(log, path):
    grouped = (
        log.groupby(["config", "epoch"])
        .agg(
            norm=("parameter_l2_norm", "mean"),
            separation=("validation_pooled_separation", "mean"),
            ece=("validation_ece", "mean"),
            margin=("validation_mean_margin", "mean"),
        )
        .reset_index()
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    specifications = [
        ("norm", "Parameter L2 norm", axes[0, 0]),
        ("separation", "Between / within scatter", axes[0, 1]),
        ("ece", "Validation ECE", axes[1, 0]),
        ("margin", "Mean true-class margin", axes[1, 1]),
    ]
    for config, values in grouped.groupby("config"):
        values = values.sort_values("epoch")
        for metric, _, axis in specifications:
            axis.plot(
                values["epoch"],
                values[metric],
                color=COLORS.get(config, "#66747a"),
                linewidth=2.2,
                label=label(config),
            )
    for _, title, axis in specifications:
        axis.set(title=title, xlabel="Epoch")
        axis.grid(alpha=0.2)
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_training_animation(log, path):
    grouped = (
        log.groupby(["config", "epoch"])
        .agg(
            accuracy=("validation_acc", "mean"),
            ece=("validation_ece", "mean"),
        )
        .reset_index()
    )
    max_epoch = int(grouped["epoch"].max())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    lines = {}
    for config in grouped["config"].unique():
        lines[(config, "accuracy")], = axes[0].plot(
            [],
            [],
            color=COLORS.get(config, "#66747a"),
            linewidth=2.5,
            label=label(config),
        )
        lines[(config, "ece")], = axes[1].plot(
            [],
            [],
            color=COLORS.get(config, "#66747a"),
            linewidth=2.5,
        )
    axes[0].set(
        xlim=(1, max(2, max_epoch)),
        ylim=(
            max(0, grouped["accuracy"].min() - 0.05),
            min(1, grouped["accuracy"].max() + 0.05),
        ),
        xlabel="Epoch",
        ylabel="Validation accuracy",
    )
    axes[1].set(
        xlim=(1, max(2, max_epoch)),
        ylim=(0, grouped["ece"].max() + 0.03),
        xlabel="Epoch",
        ylabel="Expected calibration error",
    )
    axes[0].legend(frameon=False)
    for axis in axes:
        axis.grid(alpha=0.2)

    def update(epoch):
        for config, values in grouped.groupby("config"):
            visible = values[values["epoch"] <= epoch]
            lines[(config, "accuracy")].set_data(
                visible["epoch"], visible["accuracy"]
            )
            lines[(config, "ece")].set_data(visible["epoch"], visible["ece"])
        axes[0].set_title(f"Learning through epoch {epoch}")
        axes[1].set_title(f"Calibration through epoch {epoch}")
        return tuple(lines.values())

    animation = FuncAnimation(
        fig,
        update,
        frames=range(1, max_epoch + 1),
        interval=350,
    )
    animation.save(path, writer=PillowWriter(fps=3), dpi=105)
    plt.close(fig)


def save_learning_summary(run_summary, path):
    required = {
        "median_first_learning_epoch",
        "mean_forgetting_count",
        "never_learned_fraction",
    }
    if not required.issubset(run_summary.columns):
        return False
    usable = run_summary.dropna(subset=list(required))
    if usable.empty:
        return False

    grouped = usable.groupby("config")[list(required)].mean()
    order = [condition for condition in COLORS if condition in grouped.index]
    positions = np.arange(len(order))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    metrics = [
        ("median_first_learning_epoch", "Median first-learning epoch"),
        ("mean_forgetting_count", "Mean forgetting events"),
        ("never_learned_fraction", "Never learned fraction"),
    ]
    for axis, (metric, title) in zip(axes, metrics):
        axis.bar(
            positions,
            grouped.loc[order, metric],
            color=[COLORS[name] for name in order],
        )
        axis.set_xticks(positions, [label(name) for name in order], rotation=25)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return True


def save_most_forgotten_grid(results_dir, data_dir, path):
    source = results_dir / "most_forgotten.csv"
    if not source.exists():
        return False
    rows = pd.read_csv(source)
    rows = rows[(rows["config"] == "baseline") & (rows["seed"] == 0)]
    rows = rows.drop_duplicates("example_id").head(12)
    if rows.empty:
        return False
    dataset = datasets.CIFAR10(data_dir, train=True, download=False)
    fig, axes = plt.subplots(3, 4, figsize=(10, 8))
    for axis, row in zip(axes.flat, rows.itertuples(index=False)):
        image, _ = dataset[int(row.example_id)]
        axis.imshow(image)
        axis.set_title(
            f"ID {row.example_id} | F={row.forgetting_count}\n"
            f"{row.class_name} | margin={row.final_margin:.2f}",
            fontsize=9,
        )
        axis.axis("off")
    fig.suptitle("Baseline seed 0: most-forgotten training examples", fontsize=15)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return True


def save_probe_plot(results_dir, path):
    source = results_dir / "representation_results.csv"
    if not source.exists():
        return False
    probes = pd.read_csv(source)
    convergence_columns = ["coarse_converged", "fine_converged"]
    if not set(convergence_columns).issubset(probes.columns):
        raise ValueError(
            "representation results do not record probe convergence; "
            "rerun scripts/analyze_representations.py"
        )
    if not probes[convergence_columns].astype(bool).all().all():
        raise ValueError(
            "representation results contain non-converged probes; "
            "the report will not publish them"
        )
    pooled = probes[probes["layer"] == "pooled"]
    baseline_final = probes[
        (probes["config"] == "baseline") & (probes["epoch"] == 30)
    ]
    layer_order = ["stem", "layer1", "layer2", "layer3", "pooled"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for config, values in pooled.groupby("config"):
        values = values.sort_values("epoch")
        color = COLORS.get(config, "#66747a")
        axes[0].plot(
            values["epoch"],
            values["coarse_validation_accuracy"] * 100,
            color=color,
            linewidth=2.5,
        )
        axes[0].plot(
            values["epoch"],
            values["fine_validation_accuracy"] * 100,
            color=color,
            linewidth=2,
            linestyle="--",
            alpha=0.8,
        )
    baseline_final = baseline_final.set_index("layer").loc[layer_order]
    positions = np.arange(len(layer_order))
    width = 0.38
    axes[1].bar(
        positions - width / 2,
        baseline_final["coarse_validation_accuracy"] * 100,
        width,
        color="#d79a20",
        label="Animal vs vehicle",
    )
    axes[1].bar(
        positions + width / 2,
        baseline_final["fine_validation_accuracy"] * 100,
        width,
        color="#163f4c",
        label="Ten classes",
    )
    axes[1].set_xticks(positions, layer_order, rotation=25)
    axes[0].set(
        title="Pooled probe accessibility over training",
        xlabel="Checkpoint epoch",
        ylabel="Validation probe accuracy (%)",
    )
    axes[1].set(
        title="Baseline at epoch 30 by layer",
        xlabel="Representation",
        ylabel="Validation probe accuracy (%)",
    )
    for axis in axes:
        axis.grid(axis="y", alpha=0.2)
    probe_handles = [
        Line2D([0], [0], color=COLORS[name], linewidth=2.5, label=label(name))
        for name in COLORS
    ] + [
        Line2D(
            [0],
            [0],
            color="#33484f",
            linewidth=2.5,
            label="Animal vs vehicle",
        ),
        Line2D(
            [0],
            [0],
            color="#33484f",
            linewidth=2,
            linestyle="--",
            label="Ten classes",
        ),
    ]
    axes[0].legend(
        handles=probe_handles,
        frameon=False,
        fontsize=8,
        ncol=2,
        loc="lower right",
    )
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return True


def result_rows(run_summary):
    columns = [
        ("test_accuracy", "Test accuracy", lambda value: f"{value * 100:.2f}%"),
        ("validation_ece", "Validation ECE", lambda value: f"{value:.4f}"),
        (
            "parameter_l2_norm",
            "Parameter norm",
            lambda value: f"{value:.2f}",
        ),
        (
            "validation_pooled_separation",
            "Separation ratio",
            lambda value: f"{value:.3f}",
        ),
        (
            "mean_forgetting_count",
            "Mean forgetting",
            lambda value: f"{value:.3f}",
        ),
        (
            "forgetting_margin_spearman",
            "Forgetting-margin rho",
            lambda value: f"{value:.3f}",
        ),
        (
            "forgetting_centroid_distance_spearman",
            "Forgetting-distance rho",
            lambda value: f"{value:.3f}",
        ),
    ]
    grouped = run_summary.groupby("config")
    rows = []
    for config, condition in grouped:
        cells = [
            f"<td><span class='swatch' style='background:{COLORS.get(config, '#66747a')}'></span>{html.escape(label(config))}</td>",
            f"<td>{condition['seed'].nunique()}</td>",
        ]
        for key, _, formatter in columns:
            value = condition[key].mean() if key in condition else np.nan
            cells.append(
                f"<td>{formatter(value) if pd.notna(value) else 'pending'}</td>"
            )
        rows.append("<tr>" + "".join(cells) + "</tr>")
    headings = "".join(f"<th>{title}</th>" for _, title, _ in columns)
    return headings, "\n".join(rows)


def paired_rows(results_dir):
    path = results_dir / "paired_comparisons.csv"
    if not path.exists():
        return "<tr><td colspan='6'>Available after all matched seeds finish.</td></tr>"
    comparisons = pd.read_csv(path)
    selected = comparisons[
        comparisons["metric"].isin(
            [
                "test_accuracy",
                "validation_nll",
                "validation_ece",
                "parameter_l2_norm",
                "validation_pooled_separation",
                "median_first_learning_epoch",
                "mean_forgetting_count",
                "forgetting_margin_spearman",
                "forgetting_centroid_distance_spearman",
            ]
        )
    ]
    rows = []
    for _, row in selected.iterrows():
        rows.append(
            "<tr>"
            f"<td>{html.escape(row['metric'].replace('_', ' '))}</td>"
            f"<td>{html.escape(label(row['config']))}</td>"
            f"<td>{row['mean_difference']:+.4f}</td>"
            f"<td>[{row['mean_difference'] - row['ci95_half_width']:+.4f}, "
            f"{row['mean_difference'] + row['ci95_half_width']:+.4f}]</td>"
            f"<td>{row['p_value_holm']:.4f}</td>"
            f"<td>{'yes' if row['significant_holm_0.05'] else 'no'}</td>"
            "</tr>"
        )
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        default="results/learning_dynamics_v1",
    )
    parser.add_argument(
        "--smoke-dir",
        default="results/smoke_learning_dynamics_geometry",
    )
    parser.add_argument("--site-dir", default="report")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    inputs = load_inputs(results_dir, Path(args.smoke_dir))
    run_summary = inputs["run_summary"]
    epoch_log = inputs["epoch_log"]
    mode = inputs["mode"]

    site_dir = Path(args.site_dir)
    assets = site_dir / "assets"
    public_data = site_dir / "data"
    assets.mkdir(parents=True, exist_ok=True)
    public_data.mkdir(parents=True, exist_ok=True)
    save_trajectories(epoch_log, assets / "learning_trajectories.png")
    save_mechanism_plot(epoch_log, assets / "learning_mechanisms.png")
    save_training_animation(epoch_log, assets / "learning_training.gif")
    has_learning_summary = save_learning_summary(
        run_summary, assets / "learning_events.png"
    )
    has_forgotten_grid = save_most_forgotten_grid(
        results_dir,
        Path(args.data_dir),
        assets / "most_forgotten.png",
    )
    has_probe_plot = save_probe_plot(
        results_dir,
        assets / "linear_probes.png",
    )

    public_files = [
        "epoch_log.csv",
        "run_summary.csv",
        "condition_summary.csv",
        "paired_comparisons.csv",
        "per_class_learning.csv",
        "most_forgotten.csv",
        "study_status.json",
        "representation_results.csv",
    ]
    for filename in public_files:
        source = results_dir / filename
        if source.exists():
            shutil.copy2(source, public_data / f"learning_{filename}")
    epoch_log.to_csv(public_data / "learning_epoch_log.csv", index=False)
    run_summary.to_csv(public_data / "learning_run_summary.csv", index=False)
    shutil.copy2(
        ROOT / "experiments" / "regularization" / "analysis_plan.md",
        public_data / "learning_analysis_plan.md",
    )
    shutil.copy2(
        ROOT
        / "experiments"
        / "regularization"
        / "probe_convergence_audit.md",
        public_data / "learning_probe_convergence_audit.md",
    )

    headings, rows = result_rows(run_summary)
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if mode == "complete":
        status_label = "20 / 20 runs complete"
        hero = "What changes inside a CNN while it learns?"
        warning = (
            "Five paired seeds are exploratory, not definitive. Effect sizes and "
            "intervals matter more than a winner label."
        )
    elif mode == "partial":
        status_label = (
            f"{inputs['status']['completed_runs']} / "
            f"{inputs['status']['expected_runs']} runs complete"
        )
        hero = "The evidence is still accumulating."
        warning = "This page contains partial 30-epoch results. Do not compare conditions yet."
    else:
        status_label = "CUDA pipeline smoke test"
        hero = "Instrument first. Claim later."
        warning = (
            "The visible curves are an actual engineering smoke run, not the "
            "four-condition experiment. No scientific treatment claim is valid yet."
        )

    optional_learning = (
        """
        <figure class="figure">
          <img src="assets/learning_events.png" alt="First learning and forgetting summaries">
          <figcaption>These quantities come from the complete correctness trajectory of every training example.</figcaption>
        </figure>
        """
        if has_learning_summary
        else "<p class='pending'>Learning-event comparison appears after the full matched-seed sweep.</p>"
    )
    optional_forgotten = (
        """
        <figure class="figure">
          <img src="assets/most_forgotten.png" alt="Most-forgotten CIFAR-10 examples">
          <figcaption>High forgetting is an operational event count, not evidence of human-like memory.</figcaption>
        </figure>
        """
        if has_forgotten_grid
        else "<!-- Most-forgotten image grid is available after aggregation. -->"
    )
    optional_probes = (
        """
        <figure class="figure">
          <img src="assets/linear_probes.png" alt="Coarse and fine linear probe results">
          <figcaption>All fits converged after the disclosed numerical retry. These probes use seed 0 only and measure linear accessibility, not consciousness or a human-like concept.</figcaption>
        </figure>
        """
        if has_probe_plot
        else "<p class='pending'>Checkpoint-level coarse and fine probes run after the 20 training jobs finish.</p>"
    )
    available_downloads = [
        ("learning_epoch_log.csv", "Epoch log"),
        ("learning_run_summary.csv", "Run summary"),
        ("learning_paired_comparisons.csv", "Paired comparisons"),
        ("learning_per_class_learning.csv", "Per-class learning"),
        ("learning_most_forgotten.csv", "Most-forgotten table"),
        ("learning_probe_convergence_audit.md", "Probe convergence audit"),
    ]
    download_links = "".join(
        f"<a href='data/{filename}'>{title}</a>"
        for filename, title in available_downloads
        if (public_data / filename).exists()
    )

    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Anatomy of Learning in CNNs</title>
  <style>
    :root {{
      --ink:#163f4c; --paper:#f3eddf; --white:#fffaf0; --coral:#d95f43;
      --gold:#d79a20; --teal:#198c82; --line:rgba(22,63,76,.22);
    }}
    * {{ box-sizing:border-box; }}
    body {{
      margin:0; color:var(--ink); font-family:Georgia,serif;
      background:
        radial-gradient(circle at 85% 8%, rgba(215,154,32,.22), transparent 24rem),
        repeating-linear-gradient(0deg, transparent 0 31px, rgba(22,63,76,.045) 32px),
        var(--paper);
    }}
    a {{ color:inherit; }}
    .shell {{ width:min(1180px,calc(100% - 36px)); margin:auto; }}
    nav {{ position:sticky;top:0;z-index:5;background:rgba(243,237,223,.94);border-bottom:1px solid var(--line);backdrop-filter:blur(9px); }}
    nav .shell {{ min-height:66px;display:flex;align-items:center;gap:24px; }}
    nav a {{ font:700 12px/1 Arial,sans-serif;text-decoration:none;text-transform:uppercase;letter-spacing:.08em; }}
    nav .brand {{ margin-right:auto;font-family:Georgia,serif;font-size:16px;text-transform:none;letter-spacing:0; }}
    .tag {{ border:1px solid var(--ink);padding:9px 11px;font:11px monospace; }}
    .hero {{ min-height:690px;display:grid;grid-template-columns:1.5fr .72fr;gap:70px;align-items:center;padding:80px 0; }}
    .eyebrow {{ color:var(--coral);font:700 12px monospace;letter-spacing:.16em;text-transform:uppercase; }}
    h1 {{ font-size:clamp(55px,7.5vw,104px);line-height:.91;letter-spacing:-.052em;font-weight:500;margin:22px 0 28px; }}
    .lede {{ font-size:23px;line-height:1.48;color:#526f78;max-width:780px; }}
    .hero-card {{ border:1px solid var(--ink);background:var(--white);box-shadow:13px 13px var(--gold); }}
    .hero-card h2 {{ font-size:21px;margin:0;padding:20px;border-bottom:1px solid var(--line); }}
    .hero-card ol {{ margin:0;padding:22px 22px 22px 42px; }}
    .hero-card li {{ margin:0 0 15px;line-height:1.4; }}
    .warning {{ background:var(--gold);border-block:1px solid var(--ink);padding:20px 0;font:700 15px/1.5 Arial,sans-serif; }}
    section {{ padding:86px 0;border-bottom:1px solid var(--line); }}
    .section-head {{ display:grid;grid-template-columns:120px 1fr;gap:26px;margin-bottom:40px; }}
    .section-no {{ color:var(--coral);font:700 12px monospace; }}
    h2 {{ font-size:clamp(40px,5vw,68px);line-height:1;letter-spacing:-.035em;font-weight:500;margin:0; }}
    h3 {{ font-size:27px;margin:34px 0 14px; }}
    p,li {{ line-height:1.6; }}
    .pipeline {{ display:grid;grid-template-columns:repeat(6,1fr);border:1px solid var(--line); }}
    .step {{ min-height:150px;padding:18px;border-right:1px solid var(--line);background:rgba(255,250,240,.72); }}
    .step:last-child {{ border:0; }}
    .step b {{ display:block;font:11px monospace;color:var(--coral);margin-bottom:24px; }}
    .step span {{ font-size:17px;line-height:1.3; }}
    .equation {{ background:var(--ink);color:white;padding:26px;font:17px/1.8 monospace;overflow:auto; }}
    .two {{ display:grid;grid-template-columns:1fr 1fr;gap:28px; }}
    .figure {{ margin:0;background:var(--white);border:1px solid var(--line);padding:16px;box-shadow:9px 9px #e4d8c0; }}
    .figure img,.figure video {{ display:block;width:100%;height:auto; }}
    figcaption {{ padding:12px 4px 2px;font:12px/1.5 Arial,sans-serif;color:#5c747c; }}
    .cards {{ display:grid;grid-template-columns:repeat(5,1fr);gap:16px; }}
    .card {{ background:var(--white);border-top:4px solid var(--coral);padding:20px; }}
    .card b {{ color:var(--coral);font:12px monospace; }}
    .card h3 {{ font-size:20px;margin:15px 0 10px; }}
    .table-wrap {{ overflow:auto;border:1px solid var(--line);background:var(--white); }}
    table {{ width:100%;border-collapse:collapse;min-width:920px; }}
    th {{ background:var(--ink);color:white;text-align:left;font:700 10px Arial,sans-serif;text-transform:uppercase;letter-spacing:.07em; }}
    th,td {{ padding:13px 14px;border-bottom:1px solid var(--line); }}
    td {{ font:14px Arial,sans-serif; }}
    .swatch {{ display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:8px; }}
    .pending {{ border:1px dashed var(--coral);padding:22px;background:rgba(255,250,240,.6); }}
    .downloads {{ display:flex;flex-wrap:wrap;gap:10px;margin-top:26px; }}
    .downloads a {{ border:1px solid var(--ink);background:var(--white);padding:10px 12px;text-decoration:none;font:700 11px Arial,sans-serif; }}
    footer {{ padding:34px 0 50px;font:12px/1.7 monospace; }}
    @media(max-width:900px) {{
      nav a:not(.brand) {{display:none}} .hero,.two {{grid-template-columns:1fr}}
      .pipeline {{grid-template-columns:repeat(3,1fr)}} .cards {{grid-template-columns:1fr 1fr}}
    }}
    @media(max-width:600px) {{
      .hero {{padding-top:55px}} h1 {{font-size:53px}} .section-head {{grid-template-columns:1fr}}
      .pipeline,.cards {{grid-template-columns:1fr}} .step {{border-right:0;border-bottom:1px solid var(--line);min-height:0}}
    }}
  </style>
</head>
<body>
  <nav><div class="shell">
    <a class="brand" href="index.html">ML Laboratory / Anatomy of Learning</a>
    <a href="ablation.html">V1 benchmark</a>
    <a href="#math">Math</a><a href="#evidence">Evidence</a><a href="#hypotheses">Hypotheses</a>
    <a href="#limits">Limits</a><span class="tag">{html.escape(status_label)}</span>
  </div></nav>
  <main>
    <header class="shell hero">
      <div>
        <p class="eyebrow">CIFAR-10 / regularization / representation formation</p>
        <h1>{html.escape(hero)}</h1>
        <p class="lede">A log-first study of how a fixed convolutional network learns individual examples, forms class geometry, becomes confident, forgets, and generalizes under four regularization conditions.</p>
      </div>
      <aside class="hero-card">
        <h2>The intellectual shift</h2>
        <ol>
          <li>Open one update mathematically.</li>
          <li>Track every example by stable ID.</li>
          <li>Measure margins and calibration.</li>
          <li>Measure representation geometry.</li>
          <li>Compare conditions with paired seeds.</li>
        </ol>
      </aside>
    </header>
    <div class="warning"><div class="shell">{html.escape(warning)}</div></div>

    <section id="math"><div class="shell">
      <div class="section-head"><span class="section-no">01 / ONE STEP</span><h2>The training loop is repeated calculus.</h2></div>
      <div class="pipeline">
        <div class="step"><b>01</b><span>Image tensor<br>3 x 32 x 32</span></div>
        <div class="step"><b>02</b><span>Convolutions build features</span></div>
        <div class="step"><b>03</b><span>Classifier emits 10 logits</span></div>
        <div class="step"><b>04</b><span>Softmax makes probabilities</span></div>
        <div class="step"><b>05</b><span>Cross-entropy scores error</span></div>
        <div class="step"><b>06</b><span>SGD changes parameters</span></div>
      </div>
      <figure class="figure" style="margin-top:28px">
        <video controls muted loop playsinline preload="metadata">
          <source src="assets/training_loop_manim.mp4" type="video/mp4">
          Your browser cannot play the MP4 animation. Download it below instead.
        </video>
        <figcaption>A reproducible Manim scene of one coherent numerical training step. The logits, softmax probabilities, cross-entropy, logit derivative, and SGD arithmetic are computed by the scene source rather than drawn as decorative values.</figcaption>
      </figure>
      <h3>The key derivative</h3>
      <div class="equation">p_k = exp(z_k) / sum_j exp(z_j)<br>L = -log(p_y)<br>dL/dz_k = p_k - 1[k = y]<br>dL/dW = (p - y_one_hot) h^T</div>
      <p>The executed notebook verifies the loss against PyTorch, compares every logit derivative with autograd, checks one actual CNN weight by centered finite differences, and animates 30 real final-layer gradient steps.</p>
      <div class="downloads"><a href="resnet50-3d.html">Travel through ResNet-50 in 3D</a><a href="resnet50-microscope.html">Inspect real ResNet-50 neurons</a><a href="model-3d.html">Explore the study model in interactive 3D</a><a href="notebooks/one_step_math.html">Open executed math notebook</a><a href="assets/training_loop_manim.mp4">Download Manim animation</a><a href="data/learning_analysis_plan.md">Read frozen analysis plan</a></div>
    </div></section>

    <section id="evidence"><div class="shell">
      <div class="section-head"><span class="section-no">02 / TRAJECTORY</span><h2>Accuracy is only one projection of learning.</h2></div>
      <div class="two">
        <figure class="figure"><img src="assets/learning_trajectories.png" alt="Actual train and validation trajectories"><figcaption>Lines are generated from the epoch CSV. Full-study bands span the five paired seeds.</figcaption></figure>
        <figure class="figure"><img src="assets/learning_training.gif" alt="Animated accuracy and calibration trajectories"><figcaption>Accuracy and calibration evolve together but need not improve together.</figcaption></figure>
      </div>
      <figure class="figure" style="margin-top:28px"><img src="assets/learning_mechanisms.png" alt="Norm, geometry, calibration, and margin trajectories"><figcaption>Four mechanisms: parameter scale, representation separation, calibration error, and decision margin.</figcaption></figure>
      {optional_learning}
      {optional_forgotten}
      {optional_probes}
      <h3>Condition-level outcomes</h3>
      <div class="table-wrap"><table><thead><tr><th>Condition</th><th>Seeds</th>{headings}</tr></thead><tbody>{rows}</tbody></table></div>
      <h3>Matched-seed treatment effects</h3>
      <div class="table-wrap"><table><thead><tr><th>Metric</th><th>Treatment</th><th>Mean difference</th><th>Paired 95% CI</th><th>Holm p</th><th>Significant</th></tr></thead><tbody>{paired_rows(results_dir)}</tbody></table></div>
    </div></section>

    <section id="hypotheses"><div class="shell">
      <div class="section-head"><span class="section-no">03 / BEFORE RESULTS</span><h2>Five claims that can fail.</h2></div>
      <div class="cards">
        <article class="card"><b>H1</b><h3>Weight decay</h3><p>Lower parameter norm and higher between/within representation scatter.</p></article>
        <article class="card"><b>H2</b><h3>Label smoothing</h3><p>Lower ECE and NLL even if accuracy changes little.</p></article>
        <article class="card"><b>H3</b><h3>Dropout</h3><p>Later first learning and possibly more forgetting events.</p></article>
        <article class="card"><b>H4</b><h3>Hierarchy</h3><p>Animal-versus-vehicle labels become linearly accessible before ten fine classes.</p></article>
        <article class="card"><b>H5</b><h3>Hard examples</h3><p>Frequently forgotten examples have lower margins and larger centroid distances.</p></article>
      </div>
    </div></section>

    <section id="limits"><div class="shell">
      <div class="section-head"><span class="section-no">04 / DISCIPLINE</span><h2>What the measurements do not prove.</h2></div>
      <div class="two">
        <div><h3>No cognition claim</h3><p>First-learning and forgetting are operational transitions in predictions. Linear probe accuracy means information is linearly accessible. Neither establishes consciousness, human concepts, or human memory.</p></div>
        <div><h3>No test-set tuning</h3><p>The 45,000/5,000 split and hypotheses were committed before the v2 test loader was used. The official test set is created only after epoch 30, once per completed run.</p></div>
        <div><h3>Five seeds are exploratory</h3><p>Examples are not independent treatment replicates. Associations are computed within each run, then compared across paired seeds. A later confirmatory pass needs at least ten pairs.</p></div>
        <div><h3>GroupNorm is separate</h3><p>BatchNorm versus GroupNorm belongs in a normalization-by-batch-size factorial, not in this regularization comparison.</p></div>
      </div>
      <div class="downloads">
        {download_links}
      </div>
    </div></section>
  </main>
  <footer><div class="shell">Generated {generated} from real local run artifacts / mode: {html.escape(mode)}<br>Static HTML, PNG, GIF, CSV, and an executed notebook. No private credential or checkpoint is published.</div></footer>
</body>
</html>"""
    page = "\n".join(line.rstrip() for line in page.splitlines())
    (site_dir / "learning.html").write_text(page, encoding="utf-8")
    (site_dir / "index.html").write_text(page, encoding="utf-8")
    print(
        f"learning site ({mode}) -> "
        f"{site_dir / 'index.html'} and {site_dir / 'learning.html'}"
    )


if __name__ == "__main__":
    main()
