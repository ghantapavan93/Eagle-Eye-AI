"""Build the public showcase bundle: saved runs and videos, heads pixelated.

    python -m eagleeye.showcase            # writes showcase/runs and showcase/videos

The hosted app (EAGLE_EYE_PUBLIC=1) reads only this bundle, so visitors see
the real analysis of every sample clip - timeline, incidents, evidence frames,
people, search - without anyone's face and without a GPU on the server.
Search vectors (people.npy, scenes.npy) are copied as they are: they were
computed from the original crops and cannot be turned back into images. The
re-identification vectors (reid.npy) are left out: they exist to match one
person across footage, nothing in the showcase reads them, and publishing
them would let anyone do that matching.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from .config import MODELS_DIR, RUNS_DIR, SHOWCASE_DIR, VIDEO_DIR
from .pipeline import _reroot, read_run
from .redact import redact_run_images, redact_video

KEEP = ("run.json", "people.npy", "scenes.npy", "frames", "crops")

# Fixed regions to pixelate per clip, as fractions of the frame (x1, y1, x2, y2):
# burned-in text that names a person.
MASKS = {
    "housekidnap_trim": [(0.14, 0.15, 0.29, 0.2)],  # doorbell watermark with the owner's name
}


def build(dest: Path = SHOWCASE_DIR, runs_dir: Path = RUNS_DIR, video_dir: Path = VIDEO_DIR,
          pose_weights: str = str(MODELS_DIR / "yolov8s-pose.pt"), videos: bool = True) -> list[dict]:
    out_runs, out_videos = dest / "runs", dest / "videos"
    if runs_dir.resolve() == out_runs.resolve() or video_dir.resolve() == out_videos.resolve():
        raise SystemExit("The showcase is built from runs/ and data/videos, not from itself. "
                         "Analyze the original clips first (they are not in the repository).")
    if out_runs.exists():
        shutil.rmtree(out_runs)
    out_runs.mkdir(parents=True)
    out_videos.mkdir(parents=True, exist_ok=True)
    report = []
    for run_json in sorted(runs_dir.glob("*/run.json")):
        source_dir = run_json.parent
        target = out_runs / source_dir.name
        target.mkdir()
        for name in KEEP:
            item = source_dir / name
            if item.is_dir():
                shutil.copytree(item, target / name)
            elif item.exists():
                shutil.copy2(item, target / name)
        run = read_run(target / "run.json")
        masks = MASKS.get(source_dir.name, [])
        counts = redact_run_images(run, pose_weights or None, masks=masks)
        # No machine-specific paths (they would publish the local user name):
        # every path becomes "runs/<name>/...", which read_run re-roots on load.
        run = _reroot(run, str(target), f"runs/{source_dir.name}")
        run["run_dir"] = f"runs/{source_dir.name}"
        run["source"] = Path(str(run["source"]).replace("\\", "/")).name
        for key in ("yolo_weights", "pose_weights", "world_weights"):
            if run.get("settings", {}).get(key):
                run["settings"][key] = "models/" + Path(run["settings"][key].replace("\\", "/")).name
        (target / "run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
        entry = {"run": source_dir.name, **counts}
        video = video_dir / run["source"]
        if videos and video.exists():
            entry["video"] = redact_video(video, out_videos / f"{video.stem}.mp4", pose_weights, masks=masks)
            if video.suffix.lower() != ".mp4":
                run["source"] = f"{video.stem}.mp4"
                (target / "run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
        report.append(entry)
        print(json.dumps(entry), flush=True)
    # The deploy script publishes only what is listed here.
    (dest / "manifest.json").write_text(json.dumps({"runs": [e["run"] for e in report],
                                                    "videos": sorted(p.name for p in out_videos.glob("*.mp4"))}, indent=1),
                                        encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dest", default=str(SHOWCASE_DIR))
    parser.add_argument("--no-videos", action="store_true", help="skip re-encoding the videos")
    args = parser.parse_args()
    build(Path(args.dest), videos=not args.no_videos)


if __name__ == "__main__":
    main()
