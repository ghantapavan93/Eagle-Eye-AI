"""Data and media for the public "watch it work" player.

The player replays a saved run over its face-pixelated video: boxes, body
poses, risk, the vision model's words and incidents appear at the moment the
pipeline produced them. This module turns run.json files into a compact
payload for that player and publishes the videos where Streamlit's static file
server can stream them (with HTTP range requests, so seeking works).

Nothing here re-analyses footage: every number shown is read from the run.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

# Display order and titles. Caught clips first, then correct silences, then the
# misses, which are shown on purpose: an honest demo includes its failures.
CLIPS: dict[str, str] = {
    "assualt_trim": "Sidewalk assault",
    "kidnap1": "Park abduction",
    "videoplayback (3)": "Crowded plaza",
    "normal video": "Busy street",
    "chainsnatch_trim": "Chain snatching",
    "housekidnap_trim": "Doorstep abduction, night",
    "assualt1_trim": "Person down in an alley",
    "assualt3_trim": "Market stall assault",
    "gunshot_trim": "Parking-lot shooting, night",
    "rob_trim": "Car robbery",
}
STATUS_ORDER = {"caught": 0, "quiet": 1, "false_alarm": 2, "missed": 3}
PROVIDER_LABELS = {"ollama": "running locally", "huggingface": "via Hugging Face", "hf": "via Hugging Face",
                   "openai": "via OpenAI"}
UPLOAD_TTL_S = 2 * 3600

# COCO body keypoints 5-16 (shoulders to ankles). Face points 0-4 are never
# sent to the browser: drawing them over a pixelated face would point at it.
BODY_POINTS = range(5, 17)
MIN_KEYPOINT_CONFIDENCE = 0.35
STATIC_URL_PREFIX = "app/static"


@dataclass(frozen=True)
class Verdict:
    status: str  # caught | missed | quiet | false_alarm
    label: str
    note: str


def media_slug(video_name: str) -> str:
    """A URL-safe file name: 'videoplayback (3).mp4' -> 'videoplayback-3.mp4'."""
    stem, _, suffix = video_name.rpartition(".")
    slug = re.sub(r"[^a-z0-9]+", "-", (stem or video_name).lower()).strip("-") or "clip"
    return f"{slug}.{suffix.lower() or 'mp4'}"


def publish_media(video_dir: Path, static_dir: Path, names: list[str]) -> dict[str, str]:
    """Copy videos into Streamlit's static folder; return name -> relative URL.

    A copy is skipped when an identical-size file is already there, so this is
    cheap on every rerun. Missing sources are left out of the mapping.
    """
    target_dir = static_dir / "media"
    target_dir.mkdir(parents=True, exist_ok=True)
    urls: dict[str, str] = {}
    for name in names:
        source = video_dir / name
        if not source.is_file():
            continue
        target = target_dir / media_slug(name)
        if not target.exists() or target.stat().st_size != source.stat().st_size:
            tmp = target.with_suffix(target.suffix + ".part")
            shutil.copyfile(source, tmp)
            tmp.replace(target)
        urls[name] = f"{STATIC_URL_PREFIX}/media/{target.name}"
    return urls


def verdict(run: dict, label: dict | None) -> Verdict:
    """Compare a run with its video-level label, the way the evaluation does."""
    raised = bool(run.get("incidents"))
    expected = bool(label and label.get("incident"))
    peak = max((f.get("fused_score", 0) for f in run.get("frames", [])), default=0)
    threshold = run.get("settings", {}).get("alert_threshold", 55)
    if expected and raised:
        first = run["incidents"][0]
        return Verdict("caught", "Caught", f"Alert raised at {_clock(first['start_t'])}, "
                                           f"{first.get('flag_latency_ms', 0):.0f} ms after the frame was decoded.")
    if expected:
        if not any(f.get("people") for f in run.get("frames", [])):
            why = "No person was ever visible to the detectors (the theft happens inside the car), so nothing could fire."
        elif threshold - peak <= 2:
            why = f"Peak risk {peak:.0f}, one step under the alert line of {threshold:.0f}."
        else:
            why = (f"Peak risk {peak:.0f}, under the alert line of {threshold:.0f}. Most misses come from the small "
                   "local model reading violence as ordinary.")
        return Verdict("missed", "Missed", why + " Shown on purpose.")
    if raised:
        return Verdict("false_alarm", "False alarm", "An alert was raised on a clip with no incident.")
    return Verdict("quiet", "Correctly quiet", f"No alert. Peak risk {peak:.0f} stayed under the alert line of {threshold:.0f}.")


def _is_border(line) -> bool:
    """A row or column of flat white padding or a flat black letterbox bar.

    Percentiles, not mean and spread: a few stray bright pixels at a bar's edge
    (compression) should not make a black bar count as picture.
    """
    import numpy as np

    low, high = np.percentile(line, (3, 97))
    return low > 225 or high < 28


def _border_box(frames: list) -> tuple[int, int, int, int]:
    """(top, bottom, left, right) of the picture inside borders shared by every frame.

    A line counts as border only when it is border in every frame, so a dark
    night scene is not trimmed. At most 30% is taken from each side.
    """
    h, w = frames[0].shape
    top, bottom, left, right = 0, h, 0, w

    def flat(lines: list) -> bool:
        return all(_is_border(line) for line in lines)

    for _ in range(4):  # trimming rows changes which columns look flat, and back
        before = (top, bottom, left, right)
        while top < h * 0.3 and flat([f[top, left:right] for f in frames]):
            top += 1
        while bottom > h * 0.7 and flat([f[bottom - 1, left:right] for f in frames]):
            bottom -= 1
        while left < w * 0.3 and flat([f[top:bottom, left] for f in frames]):
            left += 1
        while right > w * 0.7 and flat([f[top:bottom, right - 1] for f in frames]):
            right -= 1
        if (top, bottom, left, right) == before:
            break
    return top, bottom, left, right


def content_box(video: Path, samples: tuple[float, ...] = (0.2, 0.5, 0.8)) -> tuple[float, float, float, float] | None:
    """The part of the picture inside baked-in borders, as fractions (x, y, w, h).

    Some source clips carry white padding or black letterbox bars inside the
    video itself. Returns None when the borders are too thin to matter or the
    clip is unreadable.
    """
    import cv2

    capture = cv2.VideoCapture(str(video))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames = []
    for fraction in samples:
        capture.set(cv2.CAP_PROP_POS_FRAMES, max(int(total * fraction), 0))
        ok, frame = capture.read()
        if ok:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    capture.release()
    if not frames:
        return None
    h, w = frames[0].shape
    top, bottom, left, right = _border_box(frames)
    if (bottom - top) * (right - left) > 0.95 * h * w:
        return None
    return (left / w, top / h, (right - left) / w, (bottom - top) / h)


def evidence_image(path: Path):
    """An evidence frame as RGB, without its caption strip and baked-in borders.

    Saved evidence frames carry a dark caption strip on top ("t= 3.13s risk 61
    ALERT") above the frame. The strip is dropped (the page captions the image
    itself) and borders inside the frame are trimmed. None if unreadable.
    """
    import cv2

    image = cv2.imread(str(path))
    if image is None:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h = gray.shape[0]
    strip = 0
    for y in range(int(h * 0.15)):
        if _is_border(gray[y]) and gray[y].mean() > 200:
            strip = y
            break
    top, bottom, left, right = _border_box([gray[strip:]])
    crop = image[strip + top:strip + bottom, left:right]
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def player_payload(runs: list[dict], labels: dict, media_urls: dict[str, str], video_dir: Path | None = None) -> dict:
    """Everything the player needs, for every clip that has a video."""
    clips = []
    for run in runs:
        video = run.get("video", "")
        stem = Path(video).stem
        if video not in media_urls:
            continue
        v = verdict(run, labels.get(stem))
        clip = _clip_payload(run, stem, v, media_urls[video])
        box = content_box(video_dir / video) if video_dir and (video_dir / video).is_file() else None
        if box:
            # In the run's own pixel space, the one detections are recorded in.
            clip["crop"] = [round(box[0] * clip["width"], 1), round(box[1] * clip["height"], 1),
                            round(box[2] * clip["width"], 1), round(box[3] * clip["height"], 1)]
        clips.append(clip)
    order = list(CLIPS)
    clips.sort(key=lambda c: (STATUS_ORDER.get(c["status"], 9), order.index(c["id"]) if c["id"] in order else 99))
    return {"clips": clips, "default": clips[0]["id"] if clips else None}


def publish_payload(payload: dict, static_dir: Path) -> str:
    """Write the payload as a content-addressed JSON file; return its relative URL.

    The player fetches it once, so the (large) frame data is not resent to the
    browser on every Streamlit rerun, and a changed run gets a new URL instead
    of a stale cached copy.
    """
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    name = f"replay-{hashlib.sha256(body).hexdigest()[:12]}.json"
    target_dir = static_dir / "media"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / name
    if not target.exists():
        for old in target_dir.glob("replay-*.json"):
            old.unlink(missing_ok=True)
        tmp = target.with_suffix(".part")
        tmp.write_bytes(body)
        tmp.replace(target)
    return f"{STATIC_URL_PREFIX}/media/{name}"


def upload_verdict(run: dict) -> Verdict:
    """A visitor's clip has no label, so say only what the run did."""
    peak = max((f.get("fused_score", 0) for f in run.get("frames", [])), default=0)
    threshold = run.get("settings", {}).get("alert_threshold", 55)
    if run.get("incidents"):
        first = run["incidents"][0]
        count = len(run["incidents"])
        return Verdict("alerted", "Alert raised", f"{count} incident{'s' if count > 1 else ''}; the first at "
                                                  f"{_clock(first['start_t'])}. Check it on the footage: an alert is an aid, not a finding.")
    return Verdict("no_alert", "No alert", f"Peak risk {peak:.0f} stayed under the alert line of {threshold:.0f}.")


def upload_payload(run: dict, url: str, title: str) -> dict:
    """Payload for one clip a visitor analysed in this session."""
    clip = _clip_payload(run, "upload", upload_verdict(run), url, origin="upload")
    clip["title"] = title
    return {"clips": [clip], "default": "upload"}


def browser_copy(source: Path, target: Path, max_seconds: float, max_width: int = 960) -> None:
    """Write an H.264 copy of the analysed part of ``source`` that every browser can play.

    Uploads arrive as AVI, MOV, MKV or HEVC MP4, which many browsers cannot
    decode. Only the first ``max_seconds`` are kept: that is what was analysed.
    """
    import imageio_ffmpeg

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name("tmp-" + target.name)
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(source), "-t", f"{max_seconds:.2f}",
        "-vf", f"scale='min({max_width},iw)':-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "27",
        "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart", str(tmp),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=180)
    if result.returncode != 0 or not tmp.exists():
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Could not convert the clip for playback: {result.stderr.strip()[-300:]}")
    tmp.replace(target)


def publish_upload(run: dict, source: Path, static_dir: Path, token: str, title: str, max_seconds: float) -> str:
    """Publish a visitor's analysed clip for the player; return the data URL.

    Files go under an unguessable per-session folder (``token``), and folders
    older than two hours are removed, so a visitor's footage is neither listed
    nor kept around.
    """
    if not re.fullmatch(r"[0-9a-f]{32}", token):
        raise ValueError("token must be 32 hex characters")
    root = static_dir / "media" / "u"
    _remove_stale(root, UPLOAD_TTL_S)
    folder = root / token
    digest = hashlib.sha256(json.dumps(run.get("created", "")).encode() + str(source).encode()).hexdigest()[:10]
    video = folder / f"{digest}.mp4"
    if not video.exists():
        for old in folder.glob("*.mp4"):
            old.unlink(missing_ok=True)
        browser_copy(source, video, max_seconds)
    rel = f"{STATIC_URL_PREFIX}/media/u/{token}"
    payload = upload_payload(run, f"{rel}/{video.name}", title)
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    name = f"{hashlib.sha256(body).hexdigest()[:12]}.json"
    if not (folder / name).exists():
        for old in folder.glob("*.json"):
            old.unlink(missing_ok=True)
        (folder / name).write_bytes(body)
    return f"{rel}/{name}"


def _remove_stale(root: Path, ttl_s: float) -> None:
    if not root.is_dir():
        return
    cutoff = time.time() - ttl_s
    for folder in root.iterdir():
        try:
            if folder.is_dir() and folder.stat().st_mtime < cutoff:
                shutil.rmtree(folder, ignore_errors=True)
        except OSError:
            continue


def _clip_payload(run: dict, stem: str, v: Verdict, url: str, origin: str = "saved") -> dict:
    info = run.get("info", {})
    stats = run.get("stats", {})
    provider = run.get("provider", {})
    name = str(provider.get("name", "")).lower()
    model = str(provider.get("model", "")).strip()
    has_model = bool(model) and name not in {"", "none"}
    reports = [f.get("report") or {} for f in run.get("frames", [])]
    model_answered = any(r.get("summary") and not r.get("error") for r in reports)
    model_failed = any(r.get("error") for r in reports)
    if origin == "upload":
        if has_model and model_failed and not model_answered:
            used = "detectors and rules only (the vision model was unavailable)"
        else:
            used = model if has_model else "detectors and rules only"
        meta = "Analysed just now on this server's CPU · " + used
    else:
        meta = f"Recorded run · {model + ' on a laptop GPU' if has_model else 'rules only'} · faces pixelated"
    return {
        "id": stem,
        "title": CLIPS.get(stem, stem.replace("_", " ").title()),
        "status": v.status,
        "verdict": v.label,
        "note": v.note,
        "url": url,
        "origin": origin,
        "meta": meta,
        "where": PROVIDER_LABELS.get(name, f"via {name}" if name else ""),
        "width": info.get("width") or 1920,
        "height": info.get("height") or 1080,
        "duration": stats.get("duration_s") or 0,
        "threshold": run.get("settings", {}).get("alert_threshold", 55),
        "model": model if has_model else "none",
        "stats": {
            "frames": stats.get("frames_sampled", 0),
            "modelCalls": stats.get("vlm_calls", 0),
            "medianMs": stats.get("median_frame_to_decision_ms"),
            "skippable": stats.get("review_reduction"),
            "realtime": stats.get("realtime_factor"),
            # Unique people need re-identification embeddings (off on lite hosts);
            # without them, report the most people seen at once instead.
            "people": stats.get("unique_people") or max((f.get("people", 0) for f in run.get("frames", [])), default=0),
            "peopleLabel": "People (estimate)" if stats.get("unique_people") else "Most people in view",
        },
        "frames": [_frame_payload(f) for f in run.get("frames", [])],
        "incidents": [
            {
                "id": i["id"], "start": i["start_t"], "end": i["end_t"], "peak": i["peak_t"],
                "score": round(i["peak_score"]), "severity": i["severity"], "categories": i.get("categories", []),
                "summary": i.get("summary", ""), "reasons": i.get("reasons", [])[:4],
                "latencyMs": round(i.get("flag_latency_ms", 0)), "basis": i.get("basis", []),
            }
            for i in run.get("incidents", [])
        ],
    }


def _frame_payload(frame: dict) -> dict:
    report = frame.get("report") or {}
    summary = report.get("summary") if not report.get("error") else None
    return {
        "t": round(frame["t"], 3),
        "s": round(frame.get("fused_score", 0)),
        "g": round(frame.get("signal_score", 0)),
        "p": frame.get("people", 0),
        "f": bool(frame.get("flagged")),
        "r": [s["reason"] for s in frame.get("signals", [])][:4],
        "m": summary,
        "e": _short_error(report.get("error")),
        "d": [_detection_payload(d) for d in frame.get("detections", [])],
    }


def _short_error(error: str | None) -> str | None:
    """A model error, cut to one readable line (provider messages can be long JSON)."""
    if not error:
        return None
    # Account problems (no credit, rejected key) are the operator's business:
    # the public replay says only that the model was unavailable.
    if re.search(r"Error code: 40[123]\b|Vision model paused", str(error)):
        return "the vision model service was unavailable for this run"
    line = " ".join(str(error).split())
    return line if len(line) <= 220 else line[:217] + "..."


def _detection_payload(det: dict) -> list:
    x1, y1, x2, y2 = (round(v) for v in det["box"])
    points = None
    if det.get("keypoints"):
        points = []
        for index in BODY_POINTS:
            x, y, conf = det["keypoints"][index]
            points.append([round(x), round(y)] if conf >= MIN_KEYPOINT_CONFIDENCE else None)
    return [det.get("track_id"), det["label"], x1, y1, x2, y2, points]


def _clock(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"
