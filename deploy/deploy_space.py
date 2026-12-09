"""Publish the showcase to a Hugging Face Space (Docker SDK).

    hf auth login                       # once, with your own write token
    python deploy/deploy_space.py your-username/eagle-eye-ai

Stages only what the public image needs (code, docs, the face-pixelated
showcase bundle) and uploads it. Raw sample videos, local runs, caches and
model weights are never uploaded: the image downloads the weights itself.
Optional Space secrets: HF_TOKEN (open VLMs for uploads), EAGLE_EYE_AUTHOR.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INCLUDE = ["app.py", "requirements.txt", "Dockerfile", ".dockerignore", "LICENSE", "pytest.ini",
           ".streamlit", "eagleeye", "tests", "docs", "showcase", "data/labels.json", "data/legacy_summary_alerts.csv"]
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "case-study.html", ".qdrant", "*.lock", "dispatch_log.jsonl", "feedback.json")


def stage_showcase(target: Path) -> None:
    """Copy only the runs and videos that eagleeye.showcase built and listed:
    a local run saved into showcase/ by hand, logs, reviews and the search
    index are never published."""
    manifest_path = ROOT / "showcase" / "manifest.json"
    if not manifest_path.exists():
        sys.exit("showcase/manifest.json is missing: run  python -m eagleeye.showcase  first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out = target / "showcase"
    for run in manifest["runs"]:
        shutil.copytree(ROOT / "showcase" / "runs" / run, out / "runs" / run, ignore=SKIP)
    (out / "videos").mkdir(parents=True, exist_ok=True)
    for video in manifest["videos"]:
        shutil.copy2(ROOT / "showcase" / "videos" / video, out / "videos" / video)
    shutil.copy2(manifest_path, out / "manifest.json")


def stage(target: Path) -> None:
    for name in INCLUDE:
        source = ROOT / name
        if name == "showcase":
            stage_showcase(target)
            continue
        if not source.exists():
            continue
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, destination, ignore=SKIP)
        else:
            shutil.copy2(source, destination)
    (target / "models").mkdir(exist_ok=True)
    (target / "models" / ".gitkeep").write_text("", encoding="utf-8")
    shutil.copy2(ROOT / "deploy" / "SPACE_README.md", target / "README.md")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("space", help="username/space-name")
    parser.add_argument("--private", action="store_true", help="create the Space private (you can make it public later)")
    parser.add_argument("--dry-run", action="store_true", help="stage the files and list them; upload nothing")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="eagle-eye-space-") as tmp:
        target = Path(tmp)
        stage(target)
        files = [p for p in target.rglob("*") if p.is_file()]
        size_mb = sum(p.stat().st_size for p in files) / 1e6
        print(f"staged {len(files)} files, {size_mb:.1f} MB")
        if args.dry_run:
            for p in sorted(files)[:40]:
                print("  ", p.relative_to(target))
            return
        from huggingface_hub import HfApi

        api = HfApi()
        user = api.whoami()["name"]  # fails clearly when not logged in
        print(f"logged in as {user}; uploading to spaces/{args.space}")
        api.create_repo(args.space, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)
        api.upload_folder(folder_path=str(target), repo_id=args.space, repo_type="space",
                          commit_message="Deploy Eagle Eye AI showcase")
        print(f"done: https://huggingface.co/spaces/{args.space}  (first build takes ~10 minutes)")


if __name__ == "__main__":
    main()
