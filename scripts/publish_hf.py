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
    ".gitignore",
    ".github/workflows/pages.yml",
    "configs/**",
    "src/**",
    "scripts/build_site.py",
    "scripts/publish_hf.py",
    "tests/**",
    "notebooks/*.ipynb",
    "results/full/*.csv",
    "report/**",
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
    if not (root / "report" / "index.html").exists():
        raise SystemExit("report/index.html is missing; build the report first")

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
