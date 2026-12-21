#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$ROOT/.venv/bin/python"
RESULTS="$ROOT/results/learning_dynamics_v1"

cd "$ROOT"
mkdir -p "$RESULTS"

"$PYTHON" scripts/run_learning_study.py \
  --conditions baseline weight_decay label_smoothing dropout \
  --seeds 0 1 2 3 4 \
  --epochs 30 \
  --data-dir data \
  --results-dir results/learning_dynamics_v1 \
  --checkpoint-seeds 0 \
  --evaluate-test \
  2>&1 | tee "$RESULTS/runner.log"

"$PYTHON" scripts/analyze_learning_study.py \
  --results-dir results/learning_dynamics_v1 \
  --require-complete \
  2>&1 | tee "$RESULTS/analysis.log"

"$PYTHON" scripts/analyze_representations.py \
  --results-dir results/learning_dynamics_v1 \
  --data-dir data \
  2>&1 | tee "$RESULTS/representation_analysis.log"

MPLCONFIGDIR="$ROOT/.mplconfig" "$PYTHON" scripts/build_site.py \
  --results-dir results/full \
  --site-dir portfolio/lab

MPLCONFIGDIR="$ROOT/.mplconfig" "$PYTHON" scripts/build_learning_site.py \
  --results-dir results/learning_dynamics_v1 \
  --site-dir portfolio/lab \
  --data-dir data

MPLCONFIGDIR="$ROOT/.mplconfig" "$PYTHON" -m nbconvert \
  --to html \
  --output-dir portfolio/lab/notebooks \
  --output one_step_math \
  notebooks/04_one_step_math.ipynb

"$PYTHON" scripts/publish_hf.py \
  --message "Publish 30-epoch learning-dynamics study"
