#!/usr/bin/env python3
"""Upload the selected public project files to a Hugging Face Static Space."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path
from urllib.parse import unquote

from huggingface_hub import HfApi


PUBLIC_FILES = [
    "README.md",
    "requirements.txt",
    "requirements-manim.txt",
    ".gitignore",
    ".github/workflows/pages.yml",
    "configs/**",
    "experiments/**",
    "src/**",
    "scripts/build_site.py",
    "scripts/build_learning_site.py",
    "scripts/export_resnet50_activations.py",
    "scripts/analyze_learning_study.py",
    "scripts/analyze_representations.py",
    "scripts/run_learning_study.py",
    "scripts/run_and_publish_learning_study.sh",
    "scripts/launch_learning_study.sh",
    "scripts/publish_hf.py",
    "tests/**",
    "notebooks/*.ipynb",
    "results/full/*.csv",
    "results/learning_dynamics_v1/*.csv",
    "results/learning_dynamics_v1/*.json",
    "portfolio/**",
]


def credential_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token

    credential = subprocess.run(
        ["git", "credential", "fill"],
        input="protocol=https\nhost=huggingface.co\n\n",
        text=True,
        capture_output=True,
        check=True,
    )
    fields = dict(
        line.split("=", 1)
        for line in credential.stdout.splitlines()
        if "=" in line
    )
    if "password" not in fields:
        raise SystemExit(
            "No Hugging Face token found. Set HF_TOKEN or run "
            "'git credential approve' for huggingface.co."
        )
    return unquote(fields["password"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo-id",
        default="ak-kalashnikov/ml-ablation-laboratory",
    )
    parser.add_argument(
        "--message",
        default="Publish completed 30-epoch experiment",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    if not (root / "portfolio" / "lab" / "index.html").exists():
        raise SystemExit("portfolio/lab/index.html is missing; build the report first")

    info = HfApi().upload_folder(
        repo_id=args.repo_id,
        repo_type="space",
        folder_path=root,
        allow_patterns=PUBLIC_FILES,
        commit_message=args.message,
        token=credential_token(),
    )
    print(info.commit_url)


if __name__ == "__main__":
    main()
