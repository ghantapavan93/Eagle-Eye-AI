"""End-to-end analysis: sample -> detect/track -> signals -> describe -> fuse -> incidents.

``analyze`` is a generator of events so the Streamlit app (or a CLI) can show
progress frame by frame. Everything a person needs to verify an alert - the
annotated frame, its timestamp, the signals and the model's words - is written
to ``runs/<video>/run.json`` next to the images.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np

from .config import RUNS_DIR, SHOWCASE_RUNS, VIDEO_DIR, Settings
from .detection import Detector, annotate, crop
from .incidents import FrameResult, Incident, IncidentBuilder, fuse
from .people import group_people
from .search import body_colors
from .sampling import SourceInfo, open_source, sample_frames
from .signals import SignalEngine
from .threats import assess
from .vlm import Provider, SceneReport

GALLERY_EVERY_S = 1.0  # at most one crop per person per second
MIN_CROP_HEIGHT = 48


@dataclass
class Event:
    kind: str  # "start" | "frame" | "incident" | "incident_update" | "done"
    payload: dict


def run_dir_for(source: str | int, root: Path | None = None) -> Path:
    stem = f"live_{source}" if isinstance(source, int) else Path(str(source)).stem
    if str(source).startswith(("rtsp://", "http://", "https://")):
        stem = "stream_" + re.sub(r"[^A-Za-z0-9]+", "_", public_source(source))[-40:]
    stem = re.sub(r"[^A-Za-z0-9 _().-]+", "_", stem).strip(" .")
    # analyze() deletes the run folder first: a stem of "", "." or ".." would
    # point at the runs folder itself.
    return (root or RUNS_DIR) / (stem or "unnamed")


def public_source(source: str | int) -> str:
    """The source without credentials (rtsp://user:pass@host -> rtsp://host), for saving and display."""
    text = str(source)
    parts = urlsplit(text)
    if parts.scheme and parts.netloc and "@" in parts.netloc:
        return urlunsplit(parts._replace(netloc=parts.netloc.rsplit("@", 1)[1]))
    return text


def analyze(
    source: str | int,
    settings: Settings,
    provider: Provider,
    detector_factory: Callable[[], Detector] | None = None,
    out_dir: Path | None = None,
) -> Iterator[Event]:
    out_dir = out_dir or run_dir_for(source)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "frames").mkdir(parents=True)
    (out_dir / "crops").mkdir()

    capture, info = open_source(source)
    detector = (detector_factory or (lambda: Detector(
        settings.yolo_weights, settings.detection_confidence,
        pose_weights=settings.pose_weights or None,
        world_weights=settings.world_weights if settings.open_vocab_weapons else None,
    )))()
    person_model = scene_model = reid_model = None
    if settings.embeddings:
        from .embeddings import person_embedder, reid_embedder, scene_embedder

        person_model, scene_model, reid_model = person_embedder(), scene_embedder(), reid_embedder()
    person_vectors: list[np.ndarray] = []
    reid_vectors: list[np.ndarray] = []
    scene_vectors: list[np.ndarray] = []
    frames_by_track: dict[int, set[int]] = {}
    engine = SignalEngine()
    builder = IncidentBuilder(settings.incident_gap_s, settings.alert_threshold)
    context: deque[tuple[float, object]] = deque(maxlen=max(settings.vlm_context_frames, 1))

    frames: list[FrameResult] = []
    gallery: list[dict] = []
    last_crop_t: dict[int, float] = {}
    vlm_calls = 0
    last_vlm_t = -1e9
    started = time.perf_counter()

    yield Event("start", {"info": info.__dict__, "out_dir": str(out_dir)})
    try:
        stream = sample_frames(
            capture, info, settings.base_interval_s, settings.idle_interval_s, settings.motion_threshold,
            max_seconds=settings.live_max_seconds if info.is_live else settings.max_seconds,
        )
        for sampled in stream:
            t0 = time.perf_counter()
            detections = detector(sampled.image)
            t_detect = time.perf_counter()
            people = [d for d in detections if d.label == "person"]
            signal_score, signals = engine.update(sampled.t, detections, sampled.motion)
            annotated = annotate(sampled.image, detections)
            context.append((sampled.t, annotated))

            report: SceneReport | None = None
            due = sampled.t - last_vlm_t >= settings.vlm_heartbeat_s
            if provider.enabled and people and vlm_calls < settings.vlm_max_calls and (signal_score >= settings.vlm_risk_gate or due):
                window = list(context)
                spacing = (window[-1][0] - window[0][0]) / max(len(window) - 1, 1)
                # The model is not told what the tracker saw: fusion treats the two as
                # independent witnesses, and a primed model would just agree.
                report = provider.describe([img for _, img in window], spacing)
                vlm_calls += 1
                last_vlm_t = sampled.t
            t_vlm = time.perf_counter()

            threat = assess(f"{report.summary}. {report.evidence}") if report and report.ok else None
            described = report is not None and report.ok
            fusion = fuse(signal_score, threat, report.threat_category if described else None, report.confidence if described else 0.0)
            fused = fusion.score
            flagged = fused >= settings.alert_threshold and bool(people)

            banner = f"t={sampled.t:5.2f}s  risk {fused:.0f}" + ("  ALERT" if flagged else "")
            image_path = out_dir / "frames" / f"f{sampled.index:06d}.jpg"
            cv2.imwrite(str(image_path), annotate(sampled.image, detections, banner), [cv2.IMWRITE_JPEG_QUALITY, 82])

            descriptions = {p.get("track_id"): p.get("description", "") for p in (report.people if report and report.ok else [])}
            new_crops = []
            for det in people:
                if det.track_id is not None:
                    frames_by_track.setdefault(det.track_id, set()).add(sampled.index)
                if det.track_id is None or det.height < MIN_CROP_HEIGHT:
                    continue
                if sampled.t - last_crop_t.get(det.track_id, -1e9) < GALLERY_EVERY_S and det.track_id not in descriptions:
                    continue
                last_crop_t[det.track_id] = sampled.t
                crop_path = out_dir / "crops" / f"p{det.track_id}_f{sampled.index:06d}.jpg"
                person_crop = crop(sampled.image, det)
                cv2.imwrite(str(crop_path), person_crop)
                new_crops.append(person_crop)
                gallery.append({"track_id": det.track_id, "t": round(sampled.t, 2), "frame_index": sampled.index,
                                "path": str(crop_path), "description": descriptions.get(det.track_id, ""),
                                "confidence": det.confidence, "area": round(det.width * det.height),
                                # Garment colours once, at capture, so search never re-reads crops.
                                "colors": body_colors(person_crop)})

            done = time.perf_counter()
            result = FrameResult(
                frame_index=sampled.index,
                t=round(sampled.t, 3),
                motion=round(sampled.motion, 4),
                people=len(people),
                detections=[d.to_dict() for d in detections],
                signal_score=signal_score,
                signals=[s.to_dict() for s in signals],
                threat=threat.to_dict() if threat else None,
                report=report.to_dict() if report else None,
                fused_score=fused,
                corroborated=fusion.corroborated,
                basis=fusion.basis,
                flagged=flagged,
                image_path=str(image_path),
                latency_ms={
                    "detect": round((t_detect - t0) * 1000, 1),
                    "describe": round((t_vlm - t_detect) * 1000, 1),
                    "frame_to_decision": round((done - sampled.read_at) * 1000, 1),
                },
            )
            frames.append(result)
            # Embeddings run after the alert decision, so they never delay it.
            if scene_model is not None:
                scene_vectors.append(scene_model.embed_images([sampled.image])[0])
            if person_model is not None and new_crops:
                person_vectors.extend(person_model.embed_images(new_crops))
                reid_vectors.extend(reid_model.embed_images(new_crops))
            yield Event("frame", {"frame": result, "vlm_calls": vlm_calls})

            opened = builder.add(result, flag_latency_ms=(done - sampled.read_at) * 1000)
            if opened is not None:
                yield Event("incident", {"incident": opened})
            elif builder.escalated is not None:
                yield Event("incident_update", {"incident": builder.escalated})
    finally:
        capture.release()

    unique_people: list[dict] = []
    if person_model is not None and gallery:
        vectors = np.stack(person_vectors)
        people_found, mapping = group_people(gallery, np.stack(reid_vectors), frames_by_track)
        for item in gallery:
            item["person_id"] = mapping.get(item["track_id"])
        unique_people = [p.to_dict() for p in people_found]
        np.save(out_dir / "people.npy", vectors)
        np.save(out_dir / "reid.npy", np.stack(reid_vectors))
    if scene_model is not None and scene_vectors:
        np.save(out_dir / "scenes.npy", np.stack(scene_vectors))

    elapsed = time.perf_counter() - started
    run = _summarise(source, info, settings, provider, frames, builder.incidents, gallery, vlm_calls, elapsed)
    run["people"] = unique_people
    run["run_dir"] = str(out_dir)
    run["stats"]["unique_people"] = len(unique_people)
    run["stats"]["tracks"] = len(frames_by_track)
    (out_dir / "run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
    yield Event("done", run)


def _summarise(source, info: SourceInfo, settings: Settings, provider: Provider, frames: list[FrameResult],
               incidents: list[Incident], gallery: list[dict], vlm_calls: int, elapsed: float) -> dict:
    sampled = len(frames)
    review_frames = sum(len(i.frame_indices) for i in incidents)
    decisions = sorted(f.latency_ms["frame_to_decision"] for f in frames)
    duration = info.duration_s or (frames[-1].t if frames else 0.0)
    return {
        "source": public_source(source),
        "video": Path(public_source(source)).name if not isinstance(source, int) else f"camera {source}",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "settings": settings.to_dict(),
        "provider": {"name": provider.name, "model": provider.model},
        "info": info.__dict__,
        "stats": {
            "duration_s": round(duration, 2),
            "frames_in_source": info.frame_count,
            "frames_sampled": sampled,
            "vlm_calls": vlm_calls,
            "frames_flagged": sum(f.flagged for f in frames),
            "incidents": len(incidents),
            "processing_s": round(elapsed, 2),
            "realtime_factor": round(elapsed / duration, 2) if duration else None,
            "median_frame_to_decision_ms": decisions[len(decisions) // 2] if decisions else None,
            "p95_frame_to_decision_ms": decisions[int(len(decisions) * 0.95) - 1] if decisions else None,
            # Share of sampled frames a person no longer has to look at.
            "review_reduction": round(1 - review_frames / sampled, 3) if sampled else None,
        },
        "incidents": [i.to_dict() for i in incidents],
        "frames": [f.to_dict() for f in frames],
        "gallery": gallery,
    }


def read_run(path: Path) -> dict:
    """Load a run.json and point its file paths at where the run lives now.

    Runs store absolute paths. A run folder copied to another machine (the
    hosted showcase, a colleague's laptop) keeps working because every path
    under the old run folder is re-rooted onto the folder the file was read from.
    """
    run = json.loads(path.read_text(encoding="utf-8"))
    old = run.get("run_dir")
    new = str(path.parent)
    if old and Path(old) != path.parent:
        run = _reroot(run, old, new)
    run["run_dir"] = new
    source = str(run.get("source", ""))
    if source and not Path(source).exists():
        local = VIDEO_DIR / source.replace("\\", "/").rsplit("/", 1)[-1]
        if local.exists():
            run["source"] = str(local)
    return run


def _reroot(value, old: str, new: str):
    if isinstance(value, str):
        # Compare with forward slashes so Windows and POSIX paths match each other,
        # and whole components only: ".../kidnap1" must not match ".../kidnap1_trim".
        text, prefix = value.replace("\\", "/"), old.replace("\\", "/").rstrip("/")
        rest = text[len(prefix):]
        if text.startswith(prefix) and (not rest or rest[0] == "/"):
            return str(Path(new) / rest.lstrip("/"))
        return value
    if isinstance(value, list):
        return [_reroot(v, old, new) for v in value]
    if isinstance(value, dict):
        return {k: _reroot(v, old, new) for k, v in value.items()}
    return value


def runs_root() -> Path:
    """Where saved runs are read from: the runs folder, or the showcase bundle
    when a fresh clone has analysed nothing yet."""
    if not any(RUNS_DIR.glob("*/run.json")) and any(SHOWCASE_RUNS.glob("*/run.json")):
        return SHOWCASE_RUNS
    return RUNS_DIR


def load_runs(root: Path | None = None) -> list[dict]:
    runs = []
    for path in sorted((root or runs_root()).glob("*/run.json")):
        try:
            runs.append(read_run(path))
        except (OSError, json.JSONDecodeError):
            continue
    return runs
