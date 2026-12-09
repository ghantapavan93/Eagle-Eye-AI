"""Publish deploy/static_site/ as a free static Hugging Face Space.

Static Spaces run on HF's CDN and need no paid hardware, unlike Docker or
Gradio Spaces on cpu-basic. Build the site first with deploy/build_static.py.
Uses the token saved by `hf auth login`; never pass a token on the command line.

    python deploy/deploy_static_space.py [--repo owner/name] [--private]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import HfApi

SITE = Path(__file__).resolve().parent / "static_site"
DEFAULT_REPO = "ghantapavan93/eagle-eye-ai"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=DEFAULT_REPO, help="Space id, owner/name")
    parser.add_argument("--private", action="store_true", help="create the Space as private")
    args = parser.parse_args()

    if not (SITE / "index.html").is_file() or not (SITE / "README.md").is_file():
        print(f"{SITE} is missing index.html or README.md; run deploy/build_static.py first", file=sys.stderr)
        return 1
    if "sdk: static" not in (SITE / "README.md").read_text(encoding="utf-8"):
        print("README.md front matter must say `sdk: static`", file=sys.stderr)
        return 1

    api = HfApi()
    url = api.create_repo(args.repo, repo_type="space", space_sdk="static",
                          private=args.private, exist_ok=True)
    commit = api.upload_folder(
        repo_id=args.repo,
        repo_type="space",
        folder_path=SITE,
        commit_message="Publish Eagle Eye AI v2 showcase",
        delete_patterns=["*"],  # replace the Space contents with this build exactly
    )
    print(f"Space: {url}")
    print(f"Commit: {commit.oid}")
    print(f"Live at: https://{args.repo.replace('/', '-').lower()}.static.hf.space")
    return 0


if __name__ == "__main__":
    sys.exit(main())
