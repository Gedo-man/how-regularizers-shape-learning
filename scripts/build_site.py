#!/usr/bin/env python3
"""Build a static ML report directly from training_log.csv."""

from __future__ import annotations

import argparse
import html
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

from analyze import (
    compare_to_baseline,
    final_rows_from_log,
    summarize,
    validate_result_set,
)


COLORS = {
    "baseline": "#173b49",
    "dropout": "#e76f51",
    "groupnorm": "#8c5e3c",
    "label_smoothing": "#2a9d8f",
    "weight_decay": "#d9a62e",
}
LABELS = {
    "baseline": "Baseline",
    "dropout": "Dropout",
    "groupnorm": "GroupNorm",
    "label_smoothing": "Label smoothing",
    "weight_decay": "Weight decay",
}
CHANGE_LABELS = {
    "baseline": "Reference: BatchNorm, no added regularizer",
    "dropout": "Dropout p = 0.20",
    "groupnorm": "BatchNorm replaced by GroupNorm",
    "label_smoothing": "Label smoothing epsilon = 0.10",
    "weight_decay": "Weight decay = 5e-4",
}


def label(name: str) -> str:
    return LABELS.get(name, name.replace("_", " ").title())


def color(name: str) -> str:
    return COLORS.get(name, "#5f6c72")


def save_accuracy_plot(summary: pd.DataFrame, path: Path, epochs: int) -> None:
    ordered = summary.sort_values("mean_test_acc")
    names = ordered["config"].tolist()
    means = ordered["mean_test_acc"].to_numpy() * 100
    errors = ordered["ci95_test_acc"].fillna(0).to_numpy() * 100
    positions = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.errorbar(
        means,
        positions,
        xerr=errors,
        fmt="none",
        ecolor="#173b49",
        elinewidth=1.8,
        capsize=5,
        zorder=2,
    )
    ax.scatter(
        means,
        positions,
        s=130,
        color=[color(name) for name in names],
        edgecolor="white",
        linewidth=1.2,
        zorder=3,
    )
    span_low = min(means - errors)
    span_high = max(means + errors)
    padding = max(1.2, (span_high - span_low) * 0.25)
    ax.set_xlim(max(0, span_low - padding), min(100, span_high + padding * 1.8))
    for mean, error, position in zip(means, errors, positions):
        ax.text(
            mean + error + padding * 0.12,
            position,
            f"{mean:.2f}%",
            va="center",
            fontsize=10,
        )
    ax.set_yticks(positions, [label(name) for name in names])
    ax.set_xlabel("Mean final CIFAR-10 test accuracy with Student-t 95% CI")
    ax.set_title(f"Final test accuracy after {epochs} epochs")
    ax.grid(axis="x", alpha=0.2)
    fig.subplots_adjust(left=0.20, right=0.96, top=0.88, bottom=0.16)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def trajectory_frame(log: pd.DataFrame) -> pd.DataFrame:
    return (
        log.groupby(["config", "epoch"])["test_acc"]
        .agg(["mean", "min", "max"])
        .reset_index()
    )


def save_trajectory_plot(log: pd.DataFrame, path: Path) -> None:
    grouped = trajectory_frame(log)
    fig, ax = plt.subplots(figsize=(10, 6))
    for config, run in grouped.groupby("config"):
        run = run.sort_values("epoch")
        epochs = run["epoch"].to_numpy()
        mean = run["mean"].to_numpy() * 100
        lower = run["min"].to_numpy() * 100
        upper = run["max"].to_numpy() * 100
        ax.plot(
            epochs,
            mean,
            linewidth=2.4,
            color=color(config),
            label=label(config),
        )
        ax.fill_between(epochs, lower, upper, color=color(config), alpha=0.14)

    max_epoch = int(log["epoch"].max())
    ax.set_xlim(1, max(2, max_epoch))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean test accuracy (%)")
    ax.set_title("Training trajectory; shading spans the observed seeds")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_training_animation(log: pd.DataFrame, path: Path) -> None:
    means = trajectory_frame(log)
    max_epoch = int(means["epoch"].max())
    minimum = max(0, float(means["min"].min() * 100) - 3)
    maximum = min(100, float(means["max"].max() * 100) + 3)

    fig, ax = plt.subplots(figsize=(10, 6))
    series = {}
    lines = {}
    for config, run in means.groupby("config"):
        series[config] = run.sort_values("epoch")
        line, = ax.plot(
            [],
            [],
            linewidth=2.6,
            color=color(config),
            label=label(config),
        )
        lines[config] = line

    ax.set_xlim(1, max(2, max_epoch))
    ax.set_ylim(minimum, maximum)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean test accuracy (%)")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right")

    def update(epoch: int):
        for config, run in series.items():
            visible = run[run["epoch"] <= epoch]
            lines[config].set_data(
                visible["epoch"],
                visible["mean"] * 100,
            )
        ax.set_title(f"Actual training logs through epoch {epoch}")
        return tuple(lines.values())

    animation = FuncAnimation(
        fig,
        update,
        frames=range(1, max_epoch + 1),
        interval=500,
        repeat=True,
    )
    animation.save(path, writer=PillowWriter(fps=2), dpi=110)
    plt.close(fig)


def summary_rows(summary: pd.DataFrame) -> str:
    rows = []
    for row in summary.itertuples(index=False):
        rows.append(
            "<tr>"
            f"<td><span class='dot' style='background:{color(row.config)}'></span>"
            f"{html.escape(label(row.config))}</td>"
            f"<td>{int(row.n_seeds)}</td>"
            f"<td>{row.mean_test_acc * 100:.2f}%</td>"
            f"<td>+/- {row.ci95_test_acc * 100:.2f} pp</td>"
            f"<td>{row.mean_gen_gap * 100:.2f} pp</td>"
            "</tr>"
        )
    return "\n".join(rows)


def comparison_rows(comparison: pd.DataFrame) -> str:
    if comparison.empty:
        return (
            "<tr><td colspan='6'>No comparison is available until a non-baseline "
            "condition is complete.</td></tr>"
        )

    rows = []
    for _, row in comparison.iterrows():
        adjusted = row["p_value_holm"]
        significant = bool(row["significant_holm_0.05"])
        verdict = "distinguishable" if significant else "not distinguishable"
        rows.append(
            "<tr>"
            f"<td>{html.escape(label(row['config']))}</td>"
            f"<td>{row['mean_diff_vs_baseline'] * 100:+.2f} pp</td>"
            f"<td>[{(row['mean_diff_vs_baseline'] - row['ci95_mean_diff']) * 100:+.2f}, "
            f"{(row['mean_diff_vs_baseline'] + row['ci95_mean_diff']) * 100:+.2f}] pp</td>"
            f"<td>{row['p_value_raw']:.4f}</td>"
            f"<td>{adjusted:.4f}</td>"
            f"<td><span class='verdict {'yes' if significant else 'no'}'>"
            f"{verdict}</span></td>"
            "</tr>"
        )
    return "\n".join(rows)


def condition_cards(log: pd.DataFrame) -> str:
    cards = []
    for config in sorted(log["config"].unique()):
        rows = log[log["config"] == config]
        cards.append(
            "<article class='condition'>"
            f"<span class='condition-index'>{len(cards) + 1:02d}</span>"
            f"<h3>{html.escape(label(config))}</h3>"
            f"<p>{html.escape(CHANGE_LABELS.get(config, 'One controlled change'))}</p>"
            f"<code>{int(rows['epochs'].iloc[0])} epochs x "
            f"{rows['seed'].nunique()} seeds</code>"
            "</article>"
        )
    return "\n".join(cards)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/full")
    parser.add_argument("--site-dir", default="portfolio/lab")
    parser.add_argument("--page-name", default="ablation.html")
    parser.add_argument("--baseline", default="baseline")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    log_path = results_dir / "training_log.csv"
    if not log_path.exists():
        raise SystemExit(f"missing {log_path}; run the ablation first")

    log = pd.read_csv(log_path)
    final = final_rows_from_log(log)
    validate_result_set(final)
    summary = summarize(final)
    comparison = compare_to_baseline(final, args.baseline)

    results_dir.mkdir(parents=True, exist_ok=True)
    final.to_csv(results_dir / "run_summary.csv", index=False)
    summary.to_csv(results_dir / "summary.csv", index=False)
    comparison.to_csv(results_dir / "comparison.csv", index=False)

    site_dir = Path(args.site_dir)
    assets_dir = site_dir / "assets"
    data_dir = site_dir / "data"
    assets_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    epochs = int(log["epochs"].iloc[0])
    seeds = int(log["seed"].nunique())
    runs = int(final.shape[0])
    records = int(log.shape[0])

    save_accuracy_plot(summary, assets_dir / "accuracy_summary.png", epochs)
    save_trajectory_plot(log, assets_dir / "training_trajectories.png")
    save_training_animation(log, assets_dir / "training.gif")

    for filename in [
        "training_log.csv",
        "run_summary.csv",
        "summary.csv",
        "comparison.csv",
    ]:
        shutil.copy2(results_dir / filename, data_dir / filename)

    best = summary.iloc[0]
    baseline_mean = float(
        summary.loc[summary["config"] == args.baseline, "mean_test_acc"].iloc[0]
    )
    difference = (float(best["mean_test_acc"]) - baseline_mean) * 100
    best_name = str(best["config"])
    if best_name == args.baseline:
        result_sentence = (
            f"The baseline has the highest observed mean accuracy at "
            f"{best['mean_test_acc'] * 100:.2f}%, but uncertainty across seeds "
            "must still be reported."
        )
    else:
        match = comparison[comparison["config"] == best_name]
        adjusted = float(match["p_value_holm"].iloc[0])
        result_sentence = (
            f"{label(best_name)} leads numerically at "
            f"{best['mean_test_acc'] * 100:.2f}% ({difference:+.2f} percentage "
            f"points versus baseline); Holm-adjusted p = {adjusted:.4f}."
        )

    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="A reproducible CIFAR-10 ablation study built from public training logs.">
  <title>How Regularizers Shape Learning</title>
  <style>
    :root {{
      --ink: #173b49;
      --paper: #f4efe3;
      --paper-deep: #e9dfca;
      --accent: #e76f51;
      --gold: #d9a62e;
      --teal: #2a9d8f;
      --line: rgba(23, 59, 73, .22);
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      color: var(--ink);
      background:
        linear-gradient(rgba(23,59,73,.045) 1px, transparent 1px),
        linear-gradient(90deg, rgba(23,59,73,.045) 1px, transparent 1px),
        var(--paper);
      background-size: 36px 36px;
      font-family: Georgia, "Times New Roman", serif;
    }}
    a {{ color: inherit; }}
    .shell {{ width: min(1180px, calc(100% - 40px)); margin: auto; }}
    nav {{
      position: sticky; top: 0; z-index: 10;
      background: rgba(244,239,227,.94); border-bottom: 1px solid var(--line);
      backdrop-filter: blur(10px);
    }}
    nav .shell {{
      min-height: 68px; display: flex; align-items: center; gap: 28px;
    }}
    .brand {{ margin-right: auto; font-weight: 700; }}
    nav a {{ font: 700 13px/1.2 Arial, sans-serif; text-decoration: none; }}
    .run-tag {{
      border: 1px solid var(--line); padding: 9px 12px;
      font: 12px/1 monospace; letter-spacing: .06em;
    }}
    .hero {{
      min-height: 670px; display: grid; grid-template-columns: 1.55fr .75fr;
      gap: 70px; align-items: center; padding: 90px 0 70px;
    }}
    .eyebrow {{
      color: var(--accent); font: 700 12px/1.4 monospace;
      letter-spacing: .18em; text-transform: uppercase;
    }}
    h1 {{
      font-size: clamp(58px, 8vw, 112px); line-height: .88;
      letter-spacing: -.055em; margin: 22px 0 32px; font-weight: 500;
    }}
    .lede {{ max-width: 760px; font-size: 25px; line-height: 1.45; color: #54717b; }}
    .actions {{ display: flex; gap: 18px; align-items: center; margin-top: 34px; }}
    .button {{
      display: inline-block; background: var(--ink); color: white;
      padding: 15px 20px; text-decoration: none; font: 700 14px Arial, sans-serif;
    }}
    .text-link {{ font-weight: 700; }}
    .run-card {{ background: #f8f4eb; border: 1px solid var(--ink); box-shadow: 14px 14px var(--gold); }}
    .run-card header {{ padding: 14px 18px; border-bottom: 1px solid var(--line); font: 12px monospace; }}
    .stats {{ display: grid; grid-template-columns: 1fr 1fr; }}
    .stat {{ padding: 22px 20px; border-bottom: 1px solid var(--line); }}
    .stat:nth-child(odd) {{ border-right: 1px solid var(--line); }}
    .stat span {{ display: block; font: 11px Arial, sans-serif; letter-spacing: .1em; text-transform: uppercase; color: #69828c; }}
    .stat strong {{ display: block; font-size: 44px; font-weight: 500; margin-top: 7px; }}
    .finding {{ padding: 24px 20px; }}
    .finding b {{ display: block; color: var(--accent); font: 700 11px Arial, sans-serif; letter-spacing: .1em; text-transform: uppercase; margin-bottom: 12px; }}
    .finding p {{ font-size: 19px; line-height: 1.45; margin: 0; }}
    .warning {{ background: var(--gold); padding: 22px 0; border-block: 1px solid var(--ink); }}
    .warning .shell {{ display: grid; grid-template-columns: 130px 1fr auto; gap: 24px; align-items: center; }}
    .warning strong {{ font-size: 20px; }}
    .warning span {{ font: 11px monospace; text-transform: uppercase; }}
    section {{ padding: 90px 0; border-bottom: 1px solid var(--line); }}
    .section-head {{ display: grid; grid-template-columns: 110px 1fr; gap: 30px; margin-bottom: 42px; }}
    .section-no {{ font: 700 13px monospace; color: var(--accent); }}
    h2 {{ font-size: clamp(40px, 5vw, 72px); line-height: 1; letter-spacing: -.04em; margin: 0; font-weight: 500; }}
    .conditions {{ display: grid; grid-template-columns: repeat(5, 1fr); border: 1px solid var(--line); }}
    .condition {{ padding: 24px 18px; min-height: 205px; border-right: 1px solid var(--line); background: rgba(248,244,235,.72); }}
    .condition:last-child {{ border: 0; }}
    .condition-index {{ color: var(--accent); font: 12px monospace; }}
    .condition h3 {{ font-size: 21px; margin: 26px 0 10px; }}
    .condition p {{ min-height: 48px; line-height: 1.35; color: #58717a; }}
    .condition code {{ font-size: 10px; }}
    .visual {{
      background: #fffdf7; border: 1px solid var(--line); padding: 18px;
      box-shadow: 10px 10px var(--paper-deep);
    }}
    .visual img {{ display: block; width: 100%; height: auto; }}
    .visual figcaption {{ padding: 14px 6px 2px; font: 12px/1.5 Arial, sans-serif; color: #607781; }}
    .visual-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 28px; }}
    .table-wrap {{ overflow-x: auto; border: 1px solid var(--line); background: #faf7ef; }}
    table {{ width: 100%; border-collapse: collapse; min-width: 720px; }}
    th {{ background: var(--ink); color: white; text-align: left; font: 700 11px Arial, sans-serif; letter-spacing: .08em; text-transform: uppercase; }}
    th, td {{ padding: 15px 16px; border-bottom: 1px solid var(--line); }}
    td {{ font: 15px/1.3 Arial, sans-serif; }}
    .dot {{ width: 10px; height: 10px; display: inline-block; border-radius: 50%; margin-right: 10px; }}
    .verdict {{ display: inline-block; padding: 5px 8px; font: 700 10px Arial, sans-serif; text-transform: uppercase; }}
    .verdict.yes {{ background: #cce7df; }}
    .verdict.no {{ background: #eadfc8; }}
    .method-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 24px; }}
    .method-card {{ border-top: 4px solid var(--accent); background: #faf7ef; padding: 24px; }}
    .method-card h3 {{ font-size: 22px; margin-top: 0; }}
    .method-card p {{ line-height: 1.55; color: #526c76; }}
    .downloads {{ display: flex; flex-wrap: wrap; gap: 12px; margin-top: 30px; }}
    .downloads a {{ border: 1px solid var(--ink); padding: 11px 14px; font: 700 12px Arial, sans-serif; text-decoration: none; background: #faf7ef; }}
    footer {{ padding: 34px 0 50px; font: 12px/1.6 monospace; }}
    @media (max-width: 900px) {{
      nav a:not(.brand) {{ display: none; }}
      .hero {{ grid-template-columns: 1fr; gap: 40px; min-height: auto; padding-top: 70px; }}
      .conditions {{ grid-template-columns: 1fr 1fr; }}
      .condition {{ border-bottom: 1px solid var(--line); }}
      .visual-grid, .method-grid {{ grid-template-columns: 1fr; }}
    }}
    @media (max-width: 600px) {{
      .shell {{ width: min(100% - 24px, 1180px); }}
      h1 {{ font-size: 56px; }}
      .lede {{ font-size: 20px; }}
      .actions {{ align-items: flex-start; flex-direction: column; }}
      .warning .shell {{ grid-template-columns: 1fr; gap: 8px; }}
      .section-head {{ grid-template-columns: 1fr; gap: 12px; }}
      .conditions {{ grid-template-columns: 1fr; }}
      .condition {{ min-height: 0; border-right: 0; }}
    }}
  </style>
</head>
<body>
  <nav>
    <div class="shell">
      <a class="brand" href="#">ML / Ablation Laboratory</a>
      <a href="#experiment">Experiment</a>
      <a href="#results">Results</a>
      <a href="#dynamics">Dynamics</a>
      <a href="#method">Method</a>
      <a href="learning.html">Learning anatomy</a>
      <span class="run-tag">{epochs} EPOCHS / {seeds} SEEDS</span>
    </div>
  </nav>

  <main>
    <div class="shell hero">
      <div>
        <p class="eyebrow">CIFAR-10 / controlled regularization study</p>
        <h1>Do the settings help, or did one seed get lucky?</h1>
        <p class="lede">A log-first ablation of dropout, weight decay, label smoothing, and normalization. Every visual on this page is generated from the public epoch log.</p>
        <div class="actions">
          <a class="button" href="#results">Inspect the evidence</a>
          <a class="text-link" href="learning.html">Open the learning-dynamics study</a>
          <a class="text-link" href="data/training_log.csv">Download the complete log</a>
        </div>
      </div>
      <aside class="run-card">
        <header>RUN REPORT / {generated}</header>
        <div class="stats">
          <div class="stat"><span>Conditions</span><strong>{log['config'].nunique()}</strong></div>
          <div class="stat"><span>Seeds each</span><strong>{seeds}</strong></div>
          <div class="stat"><span>Total runs</span><strong>{runs}</strong></div>
          <div class="stat"><span>Epoch records</span><strong>{records}</strong></div>
        </div>
        <div class="finding">
          <b>Result in one sentence</b>
          <p>{html.escape(result_sentence)}</p>
        </div>
      </aside>
    </div>

    <div class="warning">
      <div class="shell">
        <strong>Read this first.</strong>
        <div>Three seeds are enough to demonstrate variance-aware analysis, but five or more would support tighter uncertainty estimates.</div>
        <span>Scope is part of the result.</span>
      </div>
    </div>

    <section id="experiment">
      <div class="shell">
        <div class="section-head">
          <span class="section-no">01 / DESIGN</span>
          <h2>One controlled change per condition.</h2>
        </div>
        <div class="conditions">{condition_cards(log)}</div>
      </div>
    </section>

    <section id="results">
      <div class="shell">
        <div class="section-head">
          <span class="section-no">02 / RESULT</span>
          <h2>Point estimates are not enough.</h2>
        </div>
        <figure class="visual">
          <img src="assets/accuracy_summary.png" alt="Mean final test accuracy with 95 percent confidence intervals">
          <figcaption>Error bars are Student-t 95% confidence intervals across seeds, not uncertainty across test examples.</figcaption>
        </figure>
        <div class="table-wrap" style="margin-top:38px">
          <table>
            <thead><tr><th>Condition</th><th>Seeds</th><th>Mean accuracy</th><th>95% CI half-width</th><th>Generalization gap</th></tr></thead>
            <tbody>{summary_rows(summary)}</tbody>
          </table>
        </div>
        <h3 style="font-size:30px;margin-top:54px">Comparisons against baseline</h3>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Condition</th><th>Paired mean difference</th><th>Paired 95% CI</th><th>Raw paired p</th><th>Holm-adjusted p</th><th>At alpha = 0.05</th></tr></thead>
            <tbody>{comparison_rows(comparison)}</tbody>
          </table>
        </div>
      </div>
    </section>

    <section id="dynamics">
      <div class="shell">
        <div class="section-head">
          <span class="section-no">03 / DYNAMICS</span>
          <h2>Watch the actual learning curves.</h2>
        </div>
        <div class="visual-grid">
          <figure class="visual">
            <img src="assets/training_trajectories.png" alt="Test accuracy trajectories across epochs">
            <figcaption>The line is the seed mean; the band spans the minimum and maximum observed seeds.</figcaption>
          </figure>
          <figure class="visual">
            <img src="assets/training.gif" alt="Animated test accuracy trajectories">
            <figcaption>The animation reveals one logged epoch at a time. It is generated from the same CSV, not simulated data.</figcaption>
          </figure>
        </div>
      </div>
    </section>

    <section id="method">
      <div class="shell">
        <div class="section-head">
          <span class="section-no">04 / METHOD</span>
          <h2>What makes the comparison defensible.</h2>
        </div>
        <div class="method-grid">
          <article class="method-card"><h3>Controlled configs</h3><p>The architecture, optimizer, augmentation, epoch count, and seeds are fixed. Each treatment changes exactly one regularization or normalization choice.</p></article>
          <article class="method-card"><h3>Clean evaluation</h3><p>Train accuracy is recomputed in evaluation mode without augmentation or dropout. The generalization gap is therefore train accuracy minus test accuracy under clean transforms.</p></article>
          <article class="method-card"><h3>Seed-aware inference</h3><p>Means use Student-t confidence intervals. Treatment effects use matched-seed differences and paired t-tests; Holm correction controls the family of four comparisons.</p></article>
        </div>
        <div class="downloads">
          <a href="data/training_log.csv">training_log.csv</a>
          <a href="data/run_summary.csv">run_summary.csv</a>
          <a href="data/summary.csv">summary.csv</a>
          <a href="data/comparison.csv">comparison.csv</a>
        </div>
      </div>
    </section>
  </main>

  <footer><div class="shell">Generated from {html.escape(str(log_path))} / {generated}<br>No server, database, notebook runtime, or JavaScript framework is required.</div></footer>
</body>
</html>
"""
    (site_dir / args.page_name).write_text(page, encoding="utf-8")
    (site_dir / ".nojekyll").write_text("", encoding="utf-8")
    (site_dir / "README.md").write_text(
        """---
title: How Regularizers Shape Learning
emoji: \U0001F4D0
colorFrom: yellow
colorTo: green
sdk: static
app_file: index.html
pinned: false
---

# How Regularizers Shape Learning

Static report generated from the public epoch-by-epoch CIFAR-10 training log.
""",
        encoding="utf-8",
    )
    print(f"site -> {site_dir / args.page_name}")


if __name__ == "__main__":
    main()
