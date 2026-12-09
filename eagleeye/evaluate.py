"""Evaluation harness: score saved runs against labelled videos.

Usage (re-analyses every labelled sample video, then scores):

    python -m eagleeye.evaluate --provider ollama
    python -m eagleeye.evaluate --provider none      # detector-only baseline
    python -m eagleeye.evaluate --score-only         # score existing runs
    python -m eagleeye.evaluate --score-only --without-model
        # replay saved runs with the vision model removed (exact: sampling and
        # detection do not depend on the model)
    python -m eagleeye.evaluate --heldout C:/data/scfd --provider ollama
        # held-out set: a folder with fight/ and noFight/ clips (the
        # Surveillance Camera Fight Dataset layout); runs go to runs/heldout/

The sample set is small (8 incident videos, 2 normal), so every number comes
with its counts. Treat it as a regression check, not a benchmark.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import DATA_DIR, MODELS_DIR, RUNS_DIR, VIDEO_DIR, Settings

LABELS_PATH = DATA_DIR / "labels.json"
HELDOUT_RUNS = RUNS_DIR / "heldout"
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
# A fight is caught when it is flagged with one of these categories.
FIGHT_CATEGORIES = ["assault", "weapon"]

# What the hackathon README states, for side-by-side display.
CLAIMS = {
    "keyword_precision": "90%+",
    "detection_and_flagging_latency": "3-5 s",
    "human_workload_reduction": "~80%",
    "videos_processed": "15",
}


def load_labels() -> dict[str, dict]:
    data = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def heldout_set(root: str | Path, per_class: int | None = None, seed: int = 0) -> tuple[dict[str, dict], dict[str, Path]]:
    """Labels and paths for a folder with ``fight/`` and ``noFight/`` clips.

    ``per_class`` draws a fixed random sample of that many clips from each
    folder (same seed, same clips), interleaved so a stopped run stays balanced.
    """
    import random

    labels, paths, per_folder = {}, {}, []
    for folder, incident in (("fight", True), ("noFight", False)):
        clips = sorted(p for p in (Path(root) / folder).iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS)
        if per_class is not None:
            clips = sorted(random.Random(seed).sample(clips, min(per_class, len(clips))))
        per_folder.append([(path, incident) for path in clips])
    for pair in zip(*per_folder):
        for path, incident in pair:
            labels[path.stem] = {"incident": incident, "accept": FIGHT_CATEGORIES if incident else []}
            paths[path.stem] = path
    if not labels:
        raise FileNotFoundError(f"no clips under {root}/fight or {root}/noFight")
    return labels, paths


def score(runs: list[dict], labels: dict[str, dict]) -> dict:
    rows = []
    for run in runs:
        stem = Path(run["video"]).stem
        label = labels.get(stem)
        if label is None:
            continue
        incidents = run.get("incidents", [])
        predicted = bool(incidents)
        categories = sorted({c for i in incidents for c in i.get("categories", [])})
        category_ok = bool(set(categories) & set(label["accept"])) if label["incident"] and predicted else None
        first_flag_ms = incidents[0]["flag_latency_ms"] if incidents else None
        rows.append({
            "video": stem,
            "expected": "incident" if label["incident"] else "normal",
            "predicted": "incident" if predicted else "normal",
            "correct": predicted == label["incident"],
            "category_ok": category_ok,
            "incidents": len(incidents),
            "categories": categories,
            "first_incident_at_s": incidents[0]["start_t"] if incidents else None,
            "frame_to_flag_ms": first_flag_ms,
            "vlm_calls": run["stats"]["vlm_calls"],
            "review_reduction": run["stats"]["review_reduction"],
            "realtime_factor": run["stats"]["realtime_factor"],
        })

    tp = sum(r["expected"] == "incident" and r["predicted"] == "incident" for r in rows)
    fp = sum(r["expected"] == "normal" and r["predicted"] == "incident" for r in rows)
    fn = sum(r["expected"] == "incident" and r["predicted"] == "normal" for r in rows)
    tn = sum(r["expected"] == "normal" and r["predicted"] == "normal" for r in rows)
    cat_checked = [r for r in rows if r["category_ok"] is not None]
    latencies = sorted(r["frame_to_flag_ms"] for r in rows if r["frame_to_flag_ms"] is not None)
    reductions = [r["review_reduction"] for r in rows if r["review_reduction"] is not None]

    def ratio(n: int, d: int) -> dict:
        return {"value": round(n / d, 3) if d else None, "n": n, "of": d}

    return {
        "rows": rows,
        "summary": {
            "videos": len(rows),
            "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn),
            "false_alarm_rate": ratio(fp, fp + tn),
            "category_accuracy": ratio(sum(r["category_ok"] for r in cat_checked), len(cat_checked)),
            "median_frame_to_flag_ms": latencies[len(latencies) // 2] if latencies else None,
            "mean_review_reduction": round(sum(reductions) / len(reductions), 3) if reductions else None,
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        },
        "claims": CLAIMS,
    }


def without_model(run: dict) -> dict:
    """The same run as if no vision model had been configured.

    Sampling, detection and signals never depend on the model, so replaying
    the saved frames with the model's report removed is exact.
    """
    from .incidents import FrameResult, IncidentBuilder, fuse

    settings = run["settings"]
    builder = IncidentBuilder(settings["incident_gap_s"], settings["alert_threshold"])
    for saved in run["frames"]:
        fusion = fuse(saved["signal_score"], None, None, 0.0)
        flagged = fusion.score >= settings["alert_threshold"] and saved["people"] > 0
        frame = FrameResult(**{**saved, "threat": None, "report": None, "fused_score": fusion.score,
                               "corroborated": fusion.corroborated, "basis": fusion.basis, "flagged": flagged})
        latency = saved["latency_ms"]
        builder.add(frame, flag_latency_ms=latency["frame_to_decision"] - latency.get("describe", 0.0))
    sampled = len(run["frames"])
    reviewed = sum(len(i.frame_indices) for i in builder.incidents)
    stats = {**run["stats"], "vlm_calls": 0, "incidents": len(builder.incidents),
             "review_reduction": round(1 - reviewed / sampled, 3) if sampled else None}
    return {**run, "incidents": [i.to_dict() for i in builder.incidents], "stats": stats}


def run_all(settings: Settings, provider_name: str, model: str, on_video=None,
            videos: dict[str, Path] | None = None, out_root: Path | None = None) -> list[dict]:
    from .pipeline import analyze
    from .vlm import make_provider

    provider = make_provider(provider_name, model)
    if videos is None:
        videos = {}
        for stem in load_labels():
            matches = list(VIDEO_DIR.glob(f"{stem}.*"))
            if matches:
                videos[stem] = matches[0]
    runs = []
    for i, (stem, path) in enumerate(videos.items(), 1):
        if on_video:
            on_video(stem, i, len(videos))
        out_dir = out_root / stem if out_root else None
        for event in analyze(str(path), settings, provider, out_dir=out_dir):
            if event.kind == "done":
                runs.append(event.payload)
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", default="ollama", choices=["ollama", "openai", "none"])
    parser.add_argument("--model", default="")
    parser.add_argument("--detector", default="s", choices=["s", "n"], help="YOLOv8 size")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--out", default="", help="write the report JSON here")
    parser.add_argument("--without-model", action="store_true", help="with --score-only: drop the vision model's reports")
    parser.add_argument("--heldout", default="", help="folder with fight/ and noFight/ clips; scored apart from the sample set")
    parser.add_argument("--per-class", type=int, default=None, help="with --heldout: fixed random sample per class")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    labels, videos, out_root = load_labels(), None, None
    if args.heldout:
        labels, videos = heldout_set(args.heldout, args.per_class, args.seed)
        out_root = HELDOUT_RUNS
    if args.score_only:
        from .pipeline import load_runs

        runs = load_runs(out_root)
        if args.without_model:
            runs = [without_model(run) for run in runs]
    else:
        # Held-out runs skip embeddings: they do not change alerting and would
        # only slow a 300-clip run.
        settings = Settings(vlm_provider=args.provider, vlm_model=args.model,
                            yolo_weights=str(MODELS_DIR / f"yolov8{args.detector}.pt"),
                            embeddings=not args.heldout)
        runs = run_all(settings, args.provider, args.model, videos=videos, out_root=out_root,
                       on_video=lambda s, i, n: print(f"analysing {s} ({i}/{n}) ...", flush=True))

    report = score(runs, labels)
    for r in report["rows"]:
        mark = "ok " if r["correct"] else "MISS"
        print(f"{mark} {r['video']:<20} expected={r['expected']:<8} got={r['predicted']:<8} cats={','.join(r['categories']) or '-'}")
    print(json.dumps(report["summary"], indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
