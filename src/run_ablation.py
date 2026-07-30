"""Run every config/seed pair sequentially and write one training log."""
import argparse
import csv
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path


def completed_runs(log_path: Path, epochs: int) -> set[tuple[str, int]]:
    if not log_path.exists():
        return set()

    observed: dict[tuple[str, int], list[int]] = defaultdict(list)
    with log_path.open(newline="") as source:
        for row in csv.DictReader(source):
            if int(row["epochs"]) == epochs:
                observed[(row["config"], int(row["seed"]))].append(int(row["epoch"]))

    expected = list(range(1, epochs + 1))
    return {
        pair
        for pair, epoch_numbers in observed.items()
        if sorted(epoch_numbers) == expected
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs-dir", default="configs")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--results-dir",
        "--out-dir",
        dest="results_dir",
        default="results/full",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="skip config/seed pairs with every requested epoch in the CSV",
    )
    args = parser.parse_args()

    configs = sorted(Path(args.configs_dir).glob("*.yaml"))
    if not configs:
        raise SystemExit(
            f"no configs found in {args.configs_dir} — run this from the project root"
        )

    train_script = Path(__file__).parent / "train.py"
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / "training_log.csv"
    complete = completed_runs(log_path, args.epochs) if args.skip_existing else set()
    sweep_started = time.time()

    print(f"running {len(configs)} configs x {len(args.seeds)} seeds "
          f"= {len(configs) * len(args.seeds)} total runs\n"
          f"configs: {[c.stem for c in configs]}")

    for config_path in configs:
        for seed in args.seeds:
            pair = (config_path.stem, seed)
            if pair in complete:
                print(f"\n=== {config_path.stem}  seed={seed} (already complete; skipped) ===")
                continue

            print(f"\n=== {config_path.stem}  seed={seed} ===")
            subprocess.run(
                [sys.executable, "-u", str(train_script),
                 "--config", str(config_path),
                 "--seed", str(seed),
                 "--epochs", str(args.epochs),
                 "--data-dir", args.data_dir,
                 "--log-file", str(log_path)],
                check=True,
            )

    elapsed = time.time() - sweep_started
    print(f"\nablation sweep complete -> {log_path} ({elapsed / 60:.1f} min)")
    print(f"next: python src/analyze.py --results-dir {results_dir}")


if __name__ == "__main__":
    main()
