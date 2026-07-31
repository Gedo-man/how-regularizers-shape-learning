"""Run the four-condition, matched-seed learning-dynamics experiment."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


PRIMARY_CONDITIONS = (
    "baseline",
    "weight_decay",
    "label_smoothing",
    "dropout",
)


def is_complete(path, epochs, require_test):
    if not path.exists():
        return False
    with path.open() as source:
        completion = json.load(source)
    return (
        completion.get("epochs") == epochs
        and (not require_test or completion.get("test_evaluated") is True)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=PRIMARY_CONDITIONS,
        default=list(PRIMARY_CONDITIONS),
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2, 3, 4],
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--results-dir",
        default="results/learning_dynamics_v1",
    )
    parser.add_argument(
        "--checkpoint-seeds",
        nargs="*",
        type=int,
        default=[0],
    )
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    python = project_root / ".venv" / "bin" / "python"
    if not python.exists():
        python = Path(sys.executable)
    results_dir = project_root / args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    for condition in args.conditions:
        for seed in args.seeds:
            run_directory = results_dir / f"{condition}_seed{seed}"
            completion = run_directory / "complete.json"
            if is_complete(completion, args.epochs, args.evaluate_test):
                print(f"skip complete: {condition} seed={seed}", flush=True)
                continue
            if run_directory.exists() and any(run_directory.iterdir()):
                raise RuntimeError(
                    f"partial run requires inspection, not silent deletion: {run_directory}"
                )

            command = [
                str(python),
                str(project_root / "src" / "train_dynamics.py"),
                "--config",
                str(project_root / "configs" / f"{condition}.yaml"),
                "--seed",
                str(seed),
                "--epochs",
                str(args.epochs),
                "--data-dir",
                str(project_root / args.data_dir),
                "--results-dir",
                str(results_dir),
            ]
            if seed in args.checkpoint_seeds:
                command.append("--save-checkpoints")
            if args.evaluate_test:
                command.append("--evaluate-test")

            print(" ".join(command), flush=True)
            if not args.dry_run:
                subprocess.run(command, cwd=project_root, check=True)


if __name__ == "__main__":
    main()
