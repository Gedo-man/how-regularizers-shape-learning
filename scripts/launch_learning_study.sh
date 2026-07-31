#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULTS="$ROOT/results/learning_dynamics_v1"
PID_FILE="$RESULTS/study.pid"
LOG_FILE="$RESULTS/study_supervisor.log"

mkdir -p "$RESULTS"

if [[ -f "$PID_FILE" ]]; then
  EXISTING_PID="$(<"$PID_FILE")"
  if kill -0 "$EXISTING_PID" 2>/dev/null; then
    echo "study is already running with PID $EXISTING_PID"
    exit 1
  fi
fi

nohup "$ROOT/scripts/run_and_publish_learning_study.sh" \
  >"$LOG_FILE" 2>&1 </dev/null &
STUDY_PID=$!
printf '%s\n' "$STUDY_PID" >"$PID_FILE"

echo "study PID: $STUDY_PID"
echo "supervisor log: $LOG_FILE"
