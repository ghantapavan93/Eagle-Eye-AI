"""Eagle Eye AI v2 - Streamlit console.

    streamlit run app.py
    EAGLE_EYE_PUBLIC=1 streamlit run app.py   # hosted showcase (see Dockerfile)

Tabs: Start here, Analyze (file, upload or live stream), Responders (alerts,
evidence packets, audit log), Suspect search, Moment search, Alert match,
Evaluation, and What changed.
"""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from eagleeye.config import (AUTHOR, AUTHOR_URL, DATA_DIR, LITE_MODE, MODELS_DIR, PROJECT_ROOT, PUBLIC_MODE, RUNS_DIR,
                              SHOWCASE_DIR, SHOWCASE_RUNS, VIDEO_DIR, Settings)
from eagleeye.detection import gpu_available
from eagleeye.evaluate import CLAIMS, load_labels, score
from eagleeye.notify import DISCLAIMER, Dispatcher, NtfyChannel, WebhookChannel, alert_from_incident, dispatcher_from_env, read_log
from eagleeye.packet import evidence_packet
from eagleeye.pipeline import analyze, load_runs, read_run, run_dir_for
from eagleeye.search import match_alert, search_moments, search_people
from eagleeye.showcase_ui import CLIPS, evidence_image, player_payload, publish_media, publish_payload, publish_upload
from eagleeye.threats import assess, legacy_check_crime, legacy_flag_is_negation_only
from eagleeye.vlm import make_provider

st.set_page_config(page_title=f"Eagle Eye AI · {AUTHOR}", page_icon="🦅", layout="wide",
                   initial_sidebar_state="collapsed" if PUBLIC_MODE else "auto",
                   menu_items={"About": f"Eagle Eye AI v2 by {AUTHOR}. Open-model CCTV alerting and search for first responders."})

SEVERITY_COLORS = {"critical": "#d7263d", "high": "#f46036", "elevated": "#e2b714", "normal": "#2e933c"}
UPLOAD_DIR = DATA_DIR / "uploads"
DISPATCH_LOG = RUNS_DIR / "dispatch_log.jsonl"
FULL = {"width": "stretch"}
PUBLIC_UPLOAD_MAX_S = 20 if LITE_MODE else 30
PUBLIC_UPLOAD_MAX_MB = 25
# Saved moment-search results for lite hosts, which cannot hold SigLIP 2
# (written by deploy/static_search.py; image paths are relative to showcase/).
SAVED_SEARCH = PROJECT_ROOT / "deploy" / "static_search.json"
PLAYER_ASSETS = PROJECT_ROOT / "eagleeye" / "ui"
REPO_URL = "https://github.com/ghantapavan93/Eagle-Eye-AI/tree/v2"

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, .stCaption {font-family: 'Inter', system-ui, sans-serif}
h1, h2, h3, h4, .hero h1 {font-family: 'Space Grotesk', 'Inter', sans-serif !important; letter-spacing: -.01em}
.block-container {padding-top: 1.6rem; max-width: 1480px}
.hero {border:1px solid rgba(127,127,127,.22);border-radius:16px;padding:22px 26px;margin-bottom:10px;
       background:linear-gradient(120deg,rgba(0,168,120,.16),rgba(30,60,90,.10) 55%,rgba(244,96,54,.12))}
.hero h1 {font-size:2.1rem;margin:0;line-height:1.15}
.hero .tag {opacity:.85;margin-top:6px;font-size:1.02rem}
.hero .by {margin-top:10px;font-size:.88rem;opacity:.85}
.hero .by a {color:inherit;font-weight:600}
.pill {display:inline-block;padding:3px 11px;border-radius:999px;font-size:.76rem;font-weight:600;margin:10px 6px 0 0;
       border:1px solid rgba(127,127,127,.35);background:rgba(127,127,127,.10)}
.pill.live {border-color:#00a878;color:#00a878}
.badge {display:inline-block;padding:2px 10px;border-radius:999px;font-size:0.78rem;font-weight:600;color:white;margin-right:6px}
.chip {display:inline-block;padding:1px 8px;border-radius:6px;font-size:0.75rem;background:rgba(127,127,127,.18);margin:0 4px 4px 0}
.muted {opacity:.7;font-size:.85rem}
.kpi {font-size:.8rem;opacity:.75}
[data-testid="stMetric"] {border:1px solid rgba(127,127,127,.2);border-radius:12px;padding:8px 12px}
[data-testid="stMetricValue"] {font-size:1.45rem}
.phone {max-width:380px;border-radius:26px;border:10px solid #1d2128;background:#0f1216;color:#e8eaed;padding:16px 14px;
        box-shadow:0 10px 30px rgba(0,0,0,.25)}
.phone .time {text-align:center;font-size:2.2rem;font-weight:300;margin:4px 0 12px}
.push {background:rgba(255,255,255,.09);border-radius:14px;padding:10px 12px;font-size:.86rem;line-height:1.35}
.push .app {font-size:.72rem;opacity:.7;text-transform:uppercase;letter-spacing:.05em;margin-bottom:3px}
.push .title {font-weight:700;margin-bottom:3px}
.push pre {white-space:pre-wrap;font-family:inherit;margin:0;opacity:.92}
.footer {margin-top:36px;padding-top:14px;border-top:1px solid rgba(127,127,127,.22);font-size:.82rem;opacity:.75}
</style>
""",
    unsafe_allow_html=True,
)


# -------------------------------------------------------------------- overview
EVAL_RUNS = {
    "01_baseline_qwen35-4b_hb3s.json": "Before: YOLOv8 boxes + qwen3.5:4b",
    "05_detector_only.json": "Open stack, no vision model (detectors + rules)",
    "04_final_qwen35-4b.json": "Open stack + qwen3.5:4b (default)",
}

STAGES = [
    ("Watch", "Samples every 0.25 s while the scene moves, 1 s while still. Files, webcams, RTSP."),
    ("Detect", "YOLOv8-pose tracks people with 17 body points; YOLOv8 finds vehicles, bags, knives; YOLO-World adds guns."),
    ("Measure", "Rules on tracks and skeletons: falls, strikes, hands up, standing over someone down, running, loitering. Each with a reason."),
    ("Describe", "A local vision model reads 3 frames only when risk rises, and returns JSON. No identity, race or age guesses."),
    ("Decide", "Written-down fusion. Every alert shows its basis: rules, rules + model, or model only (capped)."),
    ("Find", "Person search by words or photo, moment search over every frame, re-ID across tracker ids. Qdrant, on disk."),
]


HELDOUT_RUNS = {
    "07_heldout_scfd_detector_only.json": "No vision model (detectors + rules)",
    "06_heldout_scfd_qwen35-4b.json": "Open stack + qwen3.5:4b (default)",
}


def eval_table(files: dict[str, str], caught: str, alarms: str) -> bool:
    rows = []
    for name, label in files.items():
        path = PROJECT_ROOT / "docs" / "evals" / name
        if not path.exists():
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))["summary"]
        rows.append({"Setup": label, caught: pct(summary.get("recall")), alarms: pct(summary.get("false_alarm_rate")),
                     "Precision": pct(summary.get("precision"))})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, **FULL)
    return bool(rows)


def pct(metric: dict | None) -> str:
    if not metric or metric.get("value") is None:
        return "n/a"
    return f"{metric['value'] * 100:.0f}% ({metric['n']}/{metric['of']})"


def tab_overview() -> None:
    st.subheader("CCTV intelligence on open models, on one laptop GPU")
    st.markdown("Eagle Eye flags assaults, falls, snatchings and kidnappings in CCTV, shows *why* with the evidence frame, "
                "and lets a responder search the footage for a person or a moment in plain words. "
                "Every model is open-weight and runs locally: no paid API, no footage leaves the machine.")

    runs = load_runs()
    if runs:
        cols = st.columns(5)
        cols[0].metric("Videos analysed", len(runs))
        cols[1].metric("Frames read", sum(r["stats"]["frames_sampled"] for r in runs))
        cols[2].metric("Person crops indexed", sum(len(r.get("gallery", [])) for r in runs))
        cols[3].metric("People (estimate)", sum(r["stats"].get("unique_people", 0) for r in runs))
        cols[4].metric("Incidents raised", sum(r["stats"]["incidents"] for r in runs))

    st.markdown("#### How it works")
    for col, (name, text) in zip(st.columns(len(STAGES)), STAGES):
        with col.container(border=True):
            st.markdown(f"**{name}**")
            st.caption(text)

    st.markdown("#### Measured, not claimed")
    sample, heldout = st.columns(2)
    with sample:
        st.markdown("**The 10 hackathon clips** (8 incidents, 2 normal)")
        eval_table(EVAL_RUNS, "Incidents caught", "False alarms on normal clips")
        st.caption("Used while building, so a regression check. Rule fixes made after looking at a run are listed under "
                   "What changed → Open models.")
    with heldout:
        st.markdown("**Held out: Surveillance Camera Fight Dataset** (never seen while building)")
        if eval_table(HELDOUT_RUNS, "Fights caught", "False alarms on non-fight clips"):
            st.caption("50 fight + 50 non-fight two-second CCTV clips, a fixed random sample (seed 0) of the 300 in "
                       "Aktı et al., 2019 (MIT). Code frozen before the run.")
        else:
            st.caption("Not run yet: python -m eagleeye.evaluate --heldout <folder> --per-class 50")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Try it in a minute")
        st.markdown(
            "1. **Analyze** → pick `kidnap1` → risk timeline, incident card with its evidence frame and reasons, *Who was here*.\n"
            "2. **Moment search** → `a person lying on the ground`.\n"
            "3. **Suspect search** → `a woman in a pink saree`, or click *Find elsewhere* on any person.\n"
            "4. **Alert match** → paste a campus alert; get matching incidents and moments.\n"
            "5. **Evaluation** → every number with its counts."
        )
    with right:
        st.markdown("#### What it does not do")
        st.markdown(
            "- It does not identify anyone: no face recognition, no identity, race or age guesses.\n"
            "- It misses events with no visible person (a thief inside a car).\n"
            "- A small local model often reads violence as ordinary; most misses come from there.\n"
            "- People counts are estimates: someone who bends or falls may appear twice.\n"
            "- An alert is an aid for a trained responder, not a finding."
        )


# --------------------------------------------------------------------- sidebar
def sidebar() -> tuple[Settings, object]:
    st.sidebar.title("🦅 Eagle Eye AI v2")
    st.sidebar.caption(f"Detect → measure → describe → decide → alert · by {AUTHOR}")

    st.sidebar.subheader("Vision model")
    if PUBLIC_MODE:
        # Visitors never see a key field. The server's HF_TOKEN (a Space secret)
        # enables open models on Hugging Face Inference Providers.
        options = (["Hugging Face (open models)"] if os.getenv("HF_TOKEN") else []) + ["None (detector only)"]
    else:
        options = ["Local (Ollama)", "Hugging Face (open models)", "OpenAI", "None (detector only)"]
    choice = st.sidebar.radio(
        "Scene descriptions from", options,
        help="The model explains what is happening. Deterministic signals and the keyword gate decide severity.",
    )
    provider_name = {"Local (Ollama)": "ollama", "Hugging Face (open models)": "hf", "OpenAI": "openai",
                     "None (detector only)": "none"}[choice]
    model, api_key = "", None
    if provider_name == "hf":
        # Visitors pick from a fixed list: any other name would be billed to the server's token.
        model = st.sidebar.selectbox("Model", ["Qwen/Qwen3.5-9B", "google/gemma-3-27b-it", "Qwen/Qwen3.5-35B-A3B"],
                                     accept_new_options=not PUBLIC_MODE, help="Served by Hugging Face Inference Providers. Frames leave this machine.")
        if not PUBLIC_MODE:
            api_key = st.sidebar.text_input("HF token (optional if HF_TOKEN is set)", type="password") or None
    elif provider_name == "ollama":
        model = st.sidebar.selectbox(
            "Ollama model (needs vision)", ["qwen3.5:4b", "qwen3-vl:4b", "qwen3-vl:2b", "gemma3:4b", "moondream"],
            accept_new_options=True, help="Any Ollama model with vision. Pull it first: ollama pull <name>",
        )
    elif provider_name == "openai":
        model = st.sidebar.text_input("OpenAI model", "gpt-4o-mini")
        api_key = st.sidebar.text_input("API key (optional if OPENAI_API_KEY is set)", type="password") or None
    provider = make_provider(provider_name, model, api_key)
    ready, message = provider.available()
    (st.sidebar.success if ready else st.sidebar.warning)(message)

    st.sidebar.subheader("Detector")
    gpu = gpu_available()
    if LITE_MODE:
        # Fixed small models: a shared ~1 GB host cannot hold the full stack.
        weights, pose = MODELS_DIR / "yolov8n.pt", MODELS_DIR / "yolov8n-pose.pt"
        use_pose, use_world, use_embeddings = True, False, False
        st.sidebar.caption("Lite cloud build: YOLOv8n + YOLOv8n-pose on a shared CPU. Open-vocabulary weapons, "
                           "SigLIP embeddings and the vector index need the full app (GitHub, one command).")
    else:
        detector = st.sidebar.radio(
            "YOLOv8 size", ["Accurate (v8s)", "Fast (v8n)"], index=0 if gpu else 1, horizontal=True,
            help="v8s finds more people in low-quality CCTV; v8n is ~3x cheaper. Weights download once if missing.",
        )
        weights = MODELS_DIR / ("yolov8s.pt" if detector.startswith("Accurate") else "yolov8n.pt")
        pose = MODELS_DIR / "yolov8s-pose.pt"
        use_pose = st.sidebar.toggle("Pose skeletons (falls, strikes, hands up)", value=True)
        use_world = st.sidebar.toggle("Open-vocabulary weapons (gun, machete…)", value=True,
                                      help="YOLO-World zero-shot. COCO has no gun class; this adds one, at lower trust.")
        use_embeddings = st.sidebar.toggle("Embeddings (person + moment search)", value=True,
                                           help="Marqo-FashionSigLIP for people, SigLIP 2 for scenes, indexed in Qdrant.")
    st.sidebar.caption(f"Running on {'GPU (CUDA)' if gpu else 'CPU'}")

    with st.sidebar.expander("Sampling and detection", expanded=False):
        base = st.slider("Interval while moving (s)", 0.1, 1.0, 0.25, 0.05)
        idle = st.slider("Interval while still (s)", 0.25, 3.0, 1.0, 0.25)
        motion = st.slider("Motion threshold", 0.002, 0.08, 0.015, 0.001, format="%.3f")
        conf = st.slider("Detector confidence", 0.15, 0.8, 0.30, 0.05)
    with st.sidebar.expander("Alerting", expanded=False):
        threshold = st.slider("Alert threshold", 30, 95, 55)
        gate = st.slider("Describe frames with risk ≥", 0, 80, 25)
        heartbeat = st.slider("…and at least every (s)", 0.5, 10.0, 1.5, 0.5)
        max_calls = st.slider("Max model calls per video", 0, 40, 12)
        gap = st.slider("Merge flags closer than (s)", 0.5, 5.0, 2.0, 0.5)
        live_max = st.slider("Live: stop after (s)", 10, 300, 60, 10)

    settings = Settings(
        yolo_weights=str(weights), pose_weights=str(pose) if use_pose else "",
        open_vocab_weapons=use_world, embeddings=use_embeddings, base_interval_s=base, idle_interval_s=idle, motion_threshold=motion, detection_confidence=conf,
        vlm_provider=provider_name, vlm_model=model, vlm_risk_gate=gate, vlm_heartbeat_s=heartbeat,
        vlm_max_calls=max_calls, alert_threshold=threshold, incident_gap_s=gap, live_max_seconds=live_max,
    )
    if PUBLIC_MODE:
        # Bounded work for anonymous visitors, whatever the sliders say. A file
        # with no frame count is treated as live, so both limits are set.
        settings.vlm_max_calls = min(settings.vlm_max_calls, 6)
        settings.max_seconds = settings.live_max_seconds = PUBLIC_UPLOAD_MAX_S
    return settings, provider


# -------------------------------------------------------------------- helpers
@st.cache_resource(show_spinner=False)
def get_index():
    """One Qdrant client per app process (local mode holds a file lock)."""
    try:
        from eagleeye.index import Index

        return Index()
    except Exception as exc:  # qdrant missing or folder locked by another process
        st.session_state["index_error"] = f"{type(exc).__name__}: {exc}"
        return None


def synced_index(runs: list[dict]):
    if LITE_MODE:
        return None  # no embeddings on lite hosts; callers fall back to colours and words
    index = get_index()
    if index is not None:
        with st.spinner("Updating the vector index…"):
            index.sync(runs)
    elif st.session_state.get("index_error"):
        st.warning(f"Vector index unavailable ({st.session_state['index_error']}). Falling back to colours and words.")
    return index


def video_filter(runs: list[dict], key: str) -> list[str] | None:
    names = [r["video"] for r in runs]
    chosen = st.multiselect("Videos", names, default=[], key=key, placeholder="All videos")
    return chosen or None


def badge(severity: str) -> str:
    return f"<span class='badge' style='background:{SEVERITY_COLORS.get(severity, '#666')}'>{severity.upper()}</span>"


def chips(items) -> str:
    return "".join(f"<span class='chip'>{i}</span>" for i in items)


def fmt_t(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:05.2f}"


def session_dir() -> Path:
    """Public demo: each visitor's uploads and runs live in their own temporary
    folder, so nobody can overwrite the showcase or see another visitor's clip."""
    if "session_dir" not in st.session_state:
        st.session_state["session_dir"] = str(Path(tempfile.gettempdir()) / "eagle-eye-public" / uuid.uuid4().hex)
    path = Path(st.session_state["session_dir"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_location(source: str | int) -> Path:
    if PUBLIC_MODE and not isinstance(source, int) and Path(str(source)).is_relative_to(session_dir()):
        return run_dir_for(source, root=session_dir() / "runs")
    return run_dir_for(source)


def load_run(source: str | int) -> dict | None:
    candidates = [run_location(source)]
    if not isinstance(source, int):
        candidates.append(run_dir_for(source, root=SHOWCASE_RUNS))  # fresh clone: the pixelated bundle
    for folder in candidates:
        if (folder / "run.json").exists():
            return read_run(folder / "run.json")
    return None


@st.cache_resource(show_spinner=False)
def job_slot() -> threading.Semaphore:
    """One analysis at a time on the shared public server."""
    return threading.Semaphore(1)


@st.cache_data(show_spinner=False, max_entries=64)
def cached_packet(run_json: str, incident_id: int, review_json: str, dispatch_json: str) -> str:
    run = json.loads(run_json)
    incident = next(i for i in run["incidents"] if i["id"] == incident_id)
    return evidence_packet(run, incident, json.loads(review_json), json.loads(dispatch_json), AUTHOR)


def timeline(run: dict) -> go.Figure:
    frames = run["frames"]
    t = [f["t"] for f in frames]
    fig = go.Figure()
    for inc in run["incidents"]:
        fig.add_vrect(x0=inc["start_t"] - 0.1, x1=inc["end_t"] + 0.1, fillcolor=SEVERITY_COLORS[inc["severity"]],
                      opacity=0.15, line_width=0, annotation_text=f"#{inc['id']}", annotation_position="top left")
    fig.add_trace(go.Scatter(x=t, y=[f["signal_score"] for f in frames], name="Signals (deterministic)",
                             line=dict(color="#7f8c8d", width=1.5, dash="dot")))
    fig.add_trace(go.Scatter(x=t, y=[f["fused_score"] for f in frames], name="Fused risk", line=dict(color="#f46036", width=2.5)))
    described = [f for f in frames if f.get("report")]
    fig.add_trace(go.Scatter(x=[f["t"] for f in described], y=[f["fused_score"] for f in described], mode="markers",
                             name="Model described", marker=dict(symbol="diamond", size=9, color="#3d5a80"),
                             text=[(f["report"].get("summary") or f["report"].get("error") or "")[:140] for f in described],
                             hovertemplate="t=%{x:.2f}s<br>%{text}<extra></extra>"))
    fig.add_hline(y=run["settings"]["alert_threshold"], line_dash="dash", line_color="#d7263d", annotation_text="alert threshold")
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), yaxis=dict(range=[0, 100], title="risk"),
                      xaxis_title="seconds", legend=dict(orientation="h", y=1.15))
    return fig


def incidents_csv(run: dict) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["video", "incident", "severity", "start_s", "end_s", "peak_s", "peak_score", "categories", "reasons", "summary", "evidence_frame"])
    for i in run["incidents"]:
        writer.writerow([run["video"], i["id"], i["severity"], i["start_t"], i["end_t"], i["peak_t"], i["peak_score"],
                         "; ".join(i["categories"]), "; ".join(i["reasons"]), i["summary"], i["evidence_frames"][0]])
    return buf.getvalue()


def incident_report_md(run: dict) -> str:
    s = run["stats"]
    lines = [f"# Eagle Eye incident report - {run['video']}", "",
             f"Analysed {run['created']} with {run['provider']['name']} {run['provider']['model']}. "
             f"{s['frames_sampled']} frames sampled from {s['duration_s']} s; {s['vlm_calls']} model calls; {s['incidents']} incidents.", ""]
    for i in run["incidents"]:
        lines += [f"## Incident {i['id']} - {i['severity']} ({i['peak_score']:.0f}/100)",
                  f"- Time: {fmt_t(i['start_t'])} to {fmt_t(i['end_t'])} (peak {fmt_t(i['peak_t'])})",
                  f"- Categories: {', '.join(i['categories']) or 'none named'}",
                  f"- Why: {'; '.join(i['reasons']) or 'model description only'}",
                  f"- Model summary: {i['summary'] or '(none)'}",
                  f"- Evidence frame: {i['evidence_frames'][0]}", ""]
    lines.append("AI output is an aid for a trained responder, not a finding. Verify every alert against the footage.")
    return "\n".join(lines)


def feedback_path(run: dict) -> Path:
    return Path(run["run_dir"]) / "feedback.json" if run.get("run_dir") else run_dir_for(run["source"]) / "feedback.json"


@st.cache_resource(show_spinner=False)
def get_dispatcher() -> Dispatcher:
    """One dispatcher per process, so de-duplication survives Streamlit reruns.
    The public showcase never sends: visitors get a preview instead."""
    if PUBLIC_MODE:
        return Dispatcher([], "high", None)
    return dispatcher_from_env(DISPATCH_LOG)


def dispatches_for(run: dict, incident_id: int) -> list[dict]:
    return [d for d in read_log(DISPATCH_LOG) if d.get("video") == run["video"] and d.get("incident") == incident_id]


def notify_live(source, incident, run_id: str) -> None:
    dispatcher = get_dispatcher()
    if not dispatcher.enabled:
        return
    for result in dispatcher.consider(alert_from_incident(str(source), incident, run_id=run_id)):
        (st.toast if result.ok else st.warning)(f"{'Sent' if result.ok else 'Failed'} via {result.channel}: {result.detail}")


def save_feedback(run: dict, incident_id: int, verdict: str) -> None:
    if PUBLIC_MODE:  # enforced here too, not only by the disabled button
        return
    path = feedback_path(run)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[str(incident_id)] = {"verdict": verdict, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


# ------------------------------------------------------------------ results UI
def run_key(run: dict) -> str:
    """Widget-key prefix unique to one run: a live re-run of a sample clip and its
    saved run share a video name but not a folder."""
    return hashlib.sha1(f"{run.get('run_dir', '')}|{run.get('video', '')}".encode()).hexdigest()[:12]


def show_results(run: dict, video_path: str | None, compact: bool = False) -> None:
    """Full results, or with ``compact`` only what the replay player does not show:
    who was here, incident cards with the evidence packet, downloads, frame inspector."""
    s = run["stats"]
    if compact:
        _people_strip(run)
        d1, d2, d3, _ = st.columns([1, 1, 1, 3])
        d1.download_button("run.json", json.dumps(run, indent=1), file_name="eagle_eye_run.json", key=f"dj-{run_key(run)}", **FULL)
        d2.download_button("incidents.csv", incidents_csv(run), file_name="eagle_eye_incidents.csv", key=f"dc-{run_key(run)}", **FULL)
        d3.download_button("report.md", incident_report_md(run), file_name="eagle_eye_report.md", key=f"dm-{run_key(run)}", **FULL)
        _incident_cards(run)
        _frame_inspector(run)
        return
    cols = st.columns(7)
    kpis = [
        ("Duration", f"{s['duration_s']} s"),
        ("Frames sampled", s["frames_sampled"]),
        ("Model calls", s["vlm_calls"]),
        ("Incidents", s["incidents"]),
        ("Latency (median)", f"{s['median_frame_to_decision_ms'] or 0:.0f} ms"),
        ("Skippable frames", f"{(s['review_reduction'] or 0) * 100:.0f}%"),
        ("× real time", f"{s['realtime_factor']}" if s["realtime_factor"] else "-"),
    ]
    for col, (label, value) in zip(cols, kpis):
        col.metric(label, value)

    st.plotly_chart(timeline(run), **FULL)
    _people_strip(run)

    left, right = st.columns([5, 6])
    with left:
        if video_path and Path(video_path).exists():
            start = int(st.session_state.get(f"seek::{run['video']}", 0))
            st.video(video_path, start_time=start)
            st.caption(f"Playing from {fmt_t(start)}. Use “Play from here” on an incident to jump.")
        d1, d2, d3 = st.columns(3)
        d1.download_button("run.json", json.dumps(run, indent=1), file_name=f"{Path(run['video']).stem}_run.json", key=f"dj-{run_key(run)}", **FULL)
        d2.download_button("incidents.csv", incidents_csv(run), file_name=f"{Path(run['video']).stem}_incidents.csv", key=f"dc-{run_key(run)}", **FULL)
        d3.download_button("report.md", incident_report_md(run), file_name=f"{Path(run['video']).stem}_report.md", key=f"dm-{run_key(run)}", **FULL)
    with right:
        _incident_cards(run, seekable=True)
    _frame_inspector(run)


def _people_strip(run: dict) -> None:
    s = run["stats"]
    people = run.get("people", [])
    if people:
        st.markdown(f"**Who was here** · {len(people)} unique people from {s.get('tracks', len(people))} tracker ids "
                    "<span class='muted'>(ids merged when they look alike and never appear together)</span>", unsafe_allow_html=True)
        cols = st.columns(8)
        for col, person in zip(cols, people[:8]):
            with col:
                st.image(person["best_crop"], **FULL)
                st.caption(f"P{person['id']} · {fmt_t(person['first_t'])}–{fmt_t(person['last_t'])} · ids {', '.join(map(str, person['track_ids']))}")
                if not LITE_MODE and st.button("Find elsewhere", key=f"find-{run_key(run)}-{person['id']}"):
                    st.session_state["photo_query"] = person["best_crop"]
                    st.toast("Open the Suspect search tab: this person is loaded as the photo query.")


def _incident_cards(run: dict, seekable: bool = False) -> None:
    if not run["incidents"]:
        st.success("No incidents raised. Every sampled frame stayed under the alert threshold.")
    feedback = json.loads(feedback_path(run).read_text(encoding="utf-8")) if feedback_path(run).exists() else {}
    for inc in run["incidents"]:
        with st.container(border=True):
            head, img = st.columns([3, 2])
            with head:
                st.markdown(f"{badge(inc['severity'])} **Incident {inc['id']}** · {fmt_t(inc['start_t'])}–{fmt_t(inc['end_t'])} · peak {inc['peak_score']:.0f}/100",
                            unsafe_allow_html=True)
                st.markdown(chips(inc["categories"] + [f"basis: {b}" for b in inc.get("basis", [])]), unsafe_allow_html=True)
                if "model only" in inc.get("basis", []) and len(inc.get("basis", [])) == 1:
                    st.caption("Raised from the model's description alone (detector saw people but no risky motion). Capped at elevated - verify on the footage.")
                if inc["summary"]:
                    st.write(inc["summary"])
                if inc["reasons"]:
                    st.markdown("<div class='muted'>Why: " + " · ".join(html.escape(r) for r in inc["reasons"][:5]) + "</div>", unsafe_allow_html=True)
                st.markdown(f"<div class='muted'>Flagged {inc['flag_latency_ms']:.0f} ms after the frame was decoded</div>", unsafe_allow_html=True)
                b1, b2, b3 = st.columns(3)
                if seekable and b1.button("▶ Play from here", key=f"seek-{run_key(run)}-{inc['id']}"):
                    st.session_state[f"seek::{run['video']}"] = max(int(inc["start_t"]) - 1, 0)
                    st.rerun()
                review_help = "Reviews are switched off in the public demo." if PUBLIC_MODE else None
                if b2.button("✔ Confirm", key=f"ok-{run_key(run)}-{inc['id']}", disabled=PUBLIC_MODE, help=review_help):
                    save_feedback(run, inc["id"], "confirmed")
                    st.rerun()
                if b3.button("✖ False alarm", key=f"no-{run_key(run)}-{inc['id']}", disabled=PUBLIC_MODE, help=review_help):
                    save_feedback(run, inc["id"], "false_alarm")
                    st.rerun()
                verdict = feedback.get(str(inc["id"]))
                if verdict:
                    st.caption(f"Reviewer marked: {verdict['verdict'].replace('_', ' ')} ({verdict['at']})")
                r1, r2 = st.columns(2)
                dispatcher = get_dispatcher()
                send_help = ("Disabled in the public demo: see the Responders tab for what would be sent." if PUBLIC_MODE else
                             "No channel configured: see the Responders tab." if not dispatcher.enabled else
                             "Sends this incident to every configured channel and records it in the audit log.")
                if r1.button("📣 Send to responders", key=f"send-{run_key(run)}-{inc['id']}", disabled=not dispatcher.enabled,
                             help=send_help, **FULL):
                    for result in dispatcher.send(alert_from_incident(run, inc)):
                        (st.success if result.ok else st.error)(f"{result.channel}: {result.detail}")
                packet = cached_packet(json.dumps({k: run[k] for k in ("video", "source", "created", "settings", "provider", "frames", "incidents")}),
                                       inc["id"], json.dumps(verdict), json.dumps(dispatches_for(run, inc["id"])))
                r2.download_button("Evidence packet", packet,
                                   file_name=f"{Path(run['video']).stem}_incident{inc['id']}_evidence.html", mime="text/html",
                                   key=f"pkt-{run_key(run)}-{inc['id']}", help="One HTML file: frames embedded, SHA-256 of every file.", **FULL)
            with img:
                st.image(inc["evidence_frames"][0], caption=f"Evidence at {fmt_t(inc['peak_t'])}", **FULL)


def _frame_inspector(run: dict) -> None:
    with st.expander("Frame inspector - every sampled frame with its evidence"):
        frames = run["frames"]
        if frames:
            idx = st.slider("Sampled frame", 0, len(frames) - 1, 0, key=f"insp-{run_key(run)}")
            f = frames[idx]
            a, b = st.columns([3, 2])
            a.image(f["image_path"], caption=f"t={f['t']:.2f}s · fused {f['fused_score']} · signals {f['signal_score']}", **FULL)
            with b:
                st.markdown(f"**People:** {f['people']} · **motion:** {f['motion']:.3f} · **flagged:** {f['flagged']}")
                st.markdown("**Signals**")
                st.write([s["reason"] for s in f["signals"]] or "none")
                if f.get("report"):
                    st.markdown("**Model report**")
                    st.json(f["report"], expanded=False)
                if f.get("threat"):
                    st.markdown("**Keyword engine**")
                    st.json({"score": f["threat"]["score"], "categories": f["threat"]["categories"],
                             "negated": [h["term"] for h in f["threat"]["hits"] if h["negated"]]}, expanded=False)
                st.caption(f"Latency: {f['latency_ms']}")


# ----------------------------------------------------------------- live runner
def run_live(source: str | int, settings: Settings, provider, out_dir: Path | None = None) -> dict | None:
    progress = st.progress(0.0, text="Starting…")
    frame_col, side_col = st.columns([3, 2])
    frame_slot = frame_col.empty()
    stats_slot = side_col.empty()
    chart_slot = side_col.empty()
    feed = side_col.container()
    scores: list[tuple[float, float]] = []
    total = 0
    run = None
    run_id = ""
    for event in analyze(source, settings, provider, out_dir=out_dir):
        if event.kind == "start":
            total = event.payload["info"]["frame_count"]
            run_id = f"{event.payload['out_dir']}@{time.time():.0f}"
        elif event.kind == "frame":
            f = event.payload["frame"]
            scores.append((f.t, f.fused_score))
            frame_slot.image(f.image_path, **FULL)
            stats_slot.markdown(
                f"**t = {f.t:.2f}s** · people {f.people} · risk **{f.fused_score:.0f}** · model calls {event.payload['vlm_calls']}"
                + (f"<br><span class='muted'>{html.escape(f.report['summary'][:200])}</span>" if f.report and f.report.get("summary") else ""),
                unsafe_allow_html=True,
            )
            if len(scores) % 3 == 0:
                chart_slot.line_chart(pd.DataFrame(scores, columns=["t", "risk"]).set_index("t"), height=160)
            if total:
                progress.progress(min(f.frame_index / total, 1.0), text=f"Frame {f.frame_index}/{total}")
            else:
                progress.progress(min(f.t / settings.live_max_seconds, 1.0), text=f"Live {f.t:.0f}s / {settings.live_max_seconds:.0f}s")
        elif event.kind == "incident":
            inc = event.payload["incident"]
            what = ", ".join(inc.categories) or ", ".join(inc.reasons[:2])
            feed.markdown(f"{badge(inc.severity)} Incident {inc.id} at {fmt_t(inc.start_t)} · {html.escape(what)}", unsafe_allow_html=True)
            notify_live(source, inc, run_id)
        elif event.kind == "incident_update":
            inc = event.payload["incident"]
            feed.markdown(f"{badge(inc.severity)} Incident {inc.id} escalated to {inc.severity}", unsafe_allow_html=True)
            notify_live(source, inc, run_id)
        elif event.kind == "done":
            run = event.payload
    progress.empty()
    return run


# ---------------------------------------------------------------------- tabs
def tab_analyze(settings: Settings, provider) -> None:
    modes = ["Sample video", "Upload"] if PUBLIC_MODE else ["Sample video", "Upload", "Live camera / stream"]
    mode = st.radio("Source", modes, horizontal=True)
    if PUBLIC_MODE and mode == "Sample video":
        st.caption("Public demo: these are the saved analyses of the sample clips, run on a laptop GPU with qwen3.5:4b. "
                   "Heads are pixelated in every video, frame and crop.")
    source: str | int | None = None
    video_path: str | None = None
    if mode == "Sample video":
        videos = sorted(p.name for p in VIDEO_DIR.glob("*") if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"})
        name = st.selectbox("Video", videos, index=videos.index("kidnap1.mp4") if "kidnap1.mp4" in videos else 0)
        if name:
            source = video_path = str(VIDEO_DIR / name)
    elif mode == "Upload":
        upload = st.file_uploader("CCTV clip", type=["mp4", "avi", "mov", "mkv"])
        if PUBLIC_MODE:
            st.caption(f"Public demo: up to {PUBLIC_UPLOAD_MAX_MB} MB, first {PUBLIC_UPLOAD_MAX_S} s analysed, on a shared CPU (a few minutes). "
                       "Upload only footage you have the right to share. Files are deleted when the server restarts.")
            if upload and upload.size > PUBLIC_UPLOAD_MAX_MB * 1024 * 1024:
                st.error(f"That file is over {PUBLIC_UPLOAD_MAX_MB} MB.")
                upload = None
        if upload:
            folder = session_dir() / "uploads" if PUBLIC_MODE else UPLOAD_DIR
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / (Path(upload.name).name.strip(" .") or "upload.mp4")
            target.write_bytes(upload.getbuffer())
            source = video_path = str(target)
    else:
        raw = st.text_input("Webcam index or stream URL (rtsp://, http://)", "0")
        source = int(raw) if raw.strip().isdigit() else raw.strip()
        st.caption(f"Live sources run for at most {settings.live_max_seconds:.0f} s (sidebar → Alerting). Time comes from the wall clock.")

    if source is None:
        return
    go_col, info_col = st.columns([1, 4])
    locked = PUBLIC_MODE and mode == "Sample video"
    clicked = go_col.button("Analyze", type="primary", disabled=locked, **FULL,
                            help="The public demo shows the saved GPU analysis of sample clips; upload a clip to run it live." if locked else None)
    existing = load_run(source)
    if existing and not clicked:
        info_col.caption(f"Showing the saved run from {existing['created']} ({existing['provider']['name']} {existing['provider']['model']}). Click Analyze to re-run with the current settings.")
    if clicked:
        if PUBLIC_MODE:
            settings.max_seconds = PUBLIC_UPLOAD_MAX_S
        if provider.enabled:
            ok, msg = provider.available()
            if not ok:
                st.warning(f"{msg}. Running detector-only.")
                provider = make_provider("none")
        slot = job_slot()
        if PUBLIC_MODE and not slot.acquire(blocking=False):
            st.warning("Another visitor's clip is being analysed. Try again in a minute.")
            return
        try:
            existing = run_live(source, settings, provider, out_dir=run_location(source))
        except RuntimeError as exc:
            st.error(str(exc))
            return
        finally:
            if PUBLIC_MODE:
                slot.release()
    if existing:
        show_results(existing, video_path)


def tab_responders() -> None:
    st.markdown("When an incident reaches the alert level, Eagle Eye pushes a short alert to the people who respond: "
                "a phone notification, a Slack, Teams or Discord message, an email with the evidence frame, or JSON into a "
                "dispatch (CAD) system. A person always decides what happens next.")
    dispatcher = get_dispatcher()
    runs = [r for r in load_runs() if r["incidents"]]

    left, right = st.columns([5, 7])
    with left:
        st.markdown("#### What an officer receives")
        if not runs:
            st.info("No incidents yet. Analyze a sample video first.")
            return
        choices = {f"{r['video']} · incident {i['id']} · {i['severity']}": (r, i) for r in runs for i in r["incidents"]}
        default = next((k for k in choices if k.startswith("kidnap1")), next(iter(choices)))
        run, inc = choices[st.selectbox("Incident", list(choices), index=list(choices).index(default))]
        camera = st.text_input("Camera name in the alert", Path(run["video"]).stem.replace("_", " ").title())
        alert = alert_from_incident(run, inc, camera=camera)
        lines = "<br>".join(html.escape(line) for line in alert.lines())
        st.markdown(f"""<div class="phone"><div class="time">{time.strftime('%H:%M')}</div>
<div class="push"><div class="app">ntfy · Eagle Eye</div><div class="title">{html.escape(alert.title())}</div><div>{lines}</div></div></div>""",
                    unsafe_allow_html=True)
        st.image(inc["evidence_frames"][0], caption="Evidence frame: attached to email, and to ntfy only on a private server", width=380)

    with right:
        st.markdown("#### Channels")
        if PUBLIC_MODE:
            st.info("Sending is switched off in this public demo, so visitors cannot page anyone. Everything below shows "
                    "exactly what would be sent.")
        elif dispatcher.enabled:
            for channel in dispatcher.channels:
                st.markdown(f"- ✅ {channel.describe()}")
            st.caption(f"Automatic alerts at severity **{dispatcher.min_severity}** or above; each incident once per severity "
                       "(an escalation is sent again).")
            if st.button("📣 Send this incident now", type="primary"):
                for result in dispatcher.send(alert):
                    (st.success if result.ok else st.error)(f"{result.channel}: {result.detail}")
        else:
            st.warning("No channel configured. Set one or more environment variables and restart:")
            st.code("EAGLE_EYE_NTFY_TOPIC=your-private-topic            # phone push via ntfy.sh or your own server\n"
                    "EAGLE_EYE_WEBHOOK_URL=https://hooks.slack.com/...  # or Discord, Teams, any JSON endpoint\n"
                    "EAGLE_EYE_SMTP_HOST=smtp.example.org EAGLE_EYE_EMAIL_TO=duty@example.org\n"
                    "EAGLE_EYE_NOTIFY_MIN_SEVERITY=high", language="bash")

        previews = st.tabs(["Slack", "Teams", "ntfy", "JSON (CAD, n8n, Zapier)"])
        samples = [WebhookChannel("https://hooks.slack.com/services/preview").payload(alert),
                   WebhookChannel("https://example.webhook.office.com/preview").payload(alert),
                   NtfyChannel("your-topic").payload(alert),
                   WebhookChannel("https://cad.example.org/eagle-eye").payload(alert)]
        for tab, sample in zip(previews, samples):
            tab.json(sample, expanded=False)

        st.markdown("#### Run it next to the cameras")
        st.code('python -m eagleeye.watch rtsp://camera.local/stream1 --camera "Library north door" --forever', language="bash")
        st.caption("Headless: no browser needed. Each minute of footage is saved as a run, so the console shows what was sent and why. "
                   "Add --dry-run to print alerts instead of sending.")

    st.markdown("#### Audit log")
    log = read_log(DISPATCH_LOG)
    if log:
        st.dataframe(pd.DataFrame(log)[["at", "title", "channel", "ok", "manual", "detail"]], hide_index=True, **FULL)
    else:
        st.caption("Every send, automatic or by an operator, success or failure, is recorded here and in runs/dispatch_log.jsonl.")
    st.caption(DISCLAIMER + " Alerts say what was seen and why; they never name or identify anyone.")


def tab_search() -> None:
    runs = load_runs()
    st.markdown("Describe the person the way a witness would, **or** use a photo. Marqo-FashionSigLIP compares the words or the photo "
                "with every person crop; garment colours are checked on the pixels; the vision model's description of each person adds a third vote.")
    if not runs:
        st.info("Analyze at least one video first.")
        return
    index = synced_index(runs)
    if LITE_MODE:
        # Photo search compares FashionSigLIP vectors, which lite hosts do not load.
        st.caption("Lite cloud build: ranked by garment colours and the vision model's description of each person. "
                   "The visual vote and photo search need the full app.")
        mode = "Description"
    else:
        mode = st.radio("Query by", ["Description", "Photo"], horizontal=True,
                        index=1 if st.session_state.get("photo_query") else 0)
    query, image = "", None
    if mode == "Description":
        query = st.text_area("Witness description", "A man in a white t-shirt and blue jeans", height=70)
    else:
        upload = st.file_uploader("Photo of the person (a crop works best)", type=["jpg", "jpeg", "png"])
        if upload is not None:
            from PIL import Image

            image = Image.open(upload).convert("RGB")
        elif st.session_state.get("photo_query"):
            image = st.session_state["photo_query"]
        if image is not None:
            st.image(image, width=120, caption="Query")
    videos = video_filter(runs, "search-videos")
    people_points = index.count("people") if index else sum(len(r.get("gallery", [])) for r in runs)
    st.caption(f"{people_points} person crops indexed across {len(runs)} videos.")
    if st.button("Search", type="primary"):
        with st.spinner("Ranking people…"):
            st.session_state["search_results"] = search_people(query, runs, index=index, image=image, videos=videos)
    results = st.session_state.get("search_results", [])
    cols = st.columns(4)
    for i, r in enumerate(results):
        with cols[i % 4].container(border=True):
            st.image(r["path"], **FULL)
            who = f"P{r['person_id']}" if r.get("person_id") else f"#{r['track_id']}"
            st.markdown(f"**{r['score'] * 100:.0f}%** · {Path(r['video']).stem} · {who} at {fmt_t(r['t'])}")
            parts = [f"{k}: {r['score_' + k] * 100:.0f}%" for k in r["signals_used"]]
            st.caption(" · ".join(parts) or "no usable signal")
            colours = r.get("colors")
            if colours:
                st.caption("Upper: " + ", ".join(c for c, _ in colours.get("upper", [])) + " · Lower: " + ", ".join(c for c, _ in colours.get("lower", [])))
            if r.get("description"):
                st.caption(f"Model: {r['description']}")


def saved_moments() -> None:
    """Lite hosts: results computed by the full app (SigLIP 2 + Qdrant) for fixed queries."""
    saved = json.loads(SAVED_SEARCH.read_text(encoding="utf-8")) if SAVED_SEARCH.exists() else {}
    queries = {q["query"]: q["results"] for q in saved.get("moments", [])}
    if not queries:
        st.info("No saved moment searches in this build.")
        return
    st.caption("Lite cloud build: SigLIP 2 does not fit on this free host, so these are saved results from the full app "
               "for fixed queries. Run the app from GitHub to type your own.")
    query = st.selectbox("Describe the moment", list(queries))
    cols = st.columns(3)
    for i, hit in enumerate(queries[query]):
        with cols[i % 3].container(border=True):
            st.image(str(SHOWCASE_DIR / hit["path"]), **FULL)
            flag = " · 🚨 flagged" if hit.get("flagged") else ""
            st.markdown(f"**{Path(hit['video']).stem}** at {fmt_t(hit['t'])}{flag}")
            st.caption(f"similarity {hit['similarity']:.3f}")


def tab_moments() -> None:
    runs = load_runs()
    st.markdown("Search every sampled frame of every video in plain words. SigLIP 2 embeds each frame; Qdrant finds the nearest.")
    if not runs:
        st.info("Analyze at least one video first.")
        return
    if LITE_MODE:
        saved_moments()
        return
    index = synced_index(runs)
    if index is None:
        return
    query = st.text_input("Describe the moment", "a person lying on the ground")
    videos = video_filter(runs, "moment-videos")
    st.caption(f"{index.count('scenes')} frames indexed.")
    if st.button("Find moments", type="primary"):
        with st.spinner("Searching…"):
            st.session_state["moment_results"] = search_moments(query, index, videos=videos)
    results = st.session_state.get("moment_results", [])
    cols = st.columns(3)
    for i, hit in enumerate(results):
        with cols[i % 3].container(border=True):
            st.image(hit["path"], **FULL)
            flag = " · 🚨 flagged" if hit.get("flagged") else ""
            st.markdown(f"**{Path(hit['video']).stem}** at {fmt_t(hit['t'])}{flag}")
            st.caption(f"similarity {hit['similarity']:.3f} · risk {hit.get('fused_score', 0):.0f}")


def tab_alerts() -> None:
    runs = load_runs()
    st.markdown("Paste a campus alert. Incidents are ranked by shared threat category and by wording.")
    text = st.text_area(
        "Alert text",
        "A female pedestrian wearing a pink saree was walking alone when a male suspect approached from behind and snatched a gold chain from her neck.",
        height=90,
    )
    if not runs:
        st.info("Analyze at least one video first.")
        return
    alert = assess(text)
    st.markdown("Alert reads as: " + (chips(alert.categories) if alert.categories else "_no threat category_"), unsafe_allow_html=True)
    if st.button("Match incidents", type="primary"):
        with st.spinner("Matching…"):
            st.session_state["alert_results"] = match_alert(text, runs)
    for inc in st.session_state.get("alert_results", []):
        with st.container(border=True):
            a, b = st.columns([3, 2])
            a.markdown(f"**{inc['match'] * 100:.0f}% match** · {Path(inc['video']).stem} · incident {inc['id']} at {fmt_t(inc['start_t'])} {badge(inc['severity'])}",
                       unsafe_allow_html=True)
            a.markdown(("Shared: " + chips(inc["shared_categories"])) if inc["shared_categories"] else "<span class='muted'>No shared category</span>", unsafe_allow_html=True)
            a.write(inc.get("summary") or "; ".join(inc.get("reasons", [])))
            b.image(inc["evidence_frames"][0], **FULL)

    if st.session_state.get("alert_results"):
        index = synced_index(runs)
        if index is not None:
            st.markdown("**Closest moments in the footage** (scene search on the alert text, flagged or not)")
            cols = st.columns(4)
            for col, hit in zip(cols, search_moments(text, index, top_k=4)):
                col.image(hit["path"], caption=f"{Path(hit['video']).stem} at {fmt_t(hit['t'])} · {hit['similarity']:.3f}", **FULL)


def tab_evaluation(settings: Settings, provider) -> None:
    st.markdown("Scores saved runs against `data/labels.json` (8 incident clips, 2 normal). Small set: read every number with its counts.")
    c1, c2 = st.columns(2)
    if c1.button("Re-run all sample videos with current settings", type="primary", disabled=PUBLIC_MODE,
                 help="Disabled in the public demo." if PUBLIC_MODE else None) and not PUBLIC_MODE:
        labels = load_labels()
        bar = st.progress(0.0)
        name = provider.name if provider.enabled and provider.available()[0] else "none"
        prov = provider if name != "none" else make_provider("none")
        for i, stem in enumerate(labels):
            matches = list(VIDEO_DIR.glob(f"{stem}.*"))
            bar.progress(i / len(labels), text=f"Analysing {stem}…")
            if matches:
                for _ in analyze(str(matches[0]), settings, prov):
                    pass
        bar.empty()
    c2.caption("Or score whatever runs are already saved.")
    runs = load_runs()
    if not runs:
        st.info("No runs yet.")
        return
    report = score(runs, load_labels())
    s = report["summary"]

    def pct(m):
        return "n/a" if m["value"] is None else f"{m['value'] * 100:.0f}% ({m['n']}/{m['of']})"

    m = st.columns(5)
    m[0].metric("Precision (video level)", pct(s["precision"]))
    m[1].metric("Recall", pct(s["recall"]))
    m[2].metric("False alarms on normal clips", pct(s["false_alarm_rate"]))
    m[3].metric("Right category", pct(s["category_accuracy"]))
    m[4].metric("Median frame → flag", f"{s['median_frame_to_flag_ms']:.0f} ms" if s["median_frame_to_flag_ms"] else "-")
    st.dataframe(pd.DataFrame(report["rows"]), hide_index=True, **FULL)

    st.subheader("Hackathon claims vs. this measurement")
    st.table(pd.DataFrame([
        {"Claim": "Keyword precision", "README": CLAIMS["keyword_precision"], "Measured here": pct(s["precision"]) + " video-level"},
        {"Claim": "Detection + flagging latency", "README": CLAIMS["detection_and_flagging_latency"],
         "Measured here": f"{s['median_frame_to_flag_ms'] / 1000:.2f} s median frame→flag" if s["median_frame_to_flag_ms"] else "n/a"},
        {"Claim": "Human workload reduction", "README": CLAIMS["human_workload_reduction"],
         "Measured here": f"{(s['mean_review_reduction'] or 0) * 100:.0f}% of sampled frames need no review"},
        {"Claim": "Videos processed", "README": CLAIMS["videos_processed"], "Measured here": f"{s['videos']} labelled clips in the repo"},
    ]))

    st.subheader("Old keyword filter vs. new engine, on the hackathon's own summaries")
    legacy_csv = DATA_DIR / "legacy_summary_alerts.csv"
    if legacy_csv.exists():
        rows = list(csv.reader(legacy_csv.open(encoding="latin-1")))
        summaries = [s for r in rows if len(r) > 1 for s in r[1].split("\n---\n") if s.strip()]
        old = [legacy_check_crime(x) for x in summaries]
        negated_only = [x for x, o in zip(summaries, old) if o and legacy_flag_is_negation_only(x)]
        a, b, c = st.columns(3)
        a.metric("Frame summaries", len(summaries))
        b.metric("Old filter flags", sum(old))
        c.metric("Old flags that were negations", len(negated_only))
        with st.expander("Examples the old filter flagged from a negated sentence"):
            for x in negated_only[:8]:
                st.markdown(f"- {x[:300]}")


def tab_changes() -> None:
    gap, models = st.tabs(["Hackathon claims vs. v2", "Open models + Lookout review"])
    for tab, name in ((gap, "GAP_ANALYSIS.md"), (models, "OPEN_MODELS.md")):
        path = PROJECT_ROOT / "docs" / name
        tab.markdown(path.read_text(encoding="utf-8") if path.exists() else f"docs/{name} not found.")


# -------------------------------------------------------------- public showcase
# The public page leads with what was built, replayed, and puts the tools
# second. Text is kept short on purpose: the replay carries the explanation.
SHOWCASE_CSS = """
<style>
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer {display:none !important}
header[data-testid="stHeader"] {background:transparent}
.sc-hero [data-testid="stHeaderActionElements"], .sc-section [data-testid="stHeaderActionElements"] {display:none}
.block-container {padding-top:2.2rem; max-width:1320px}
.sc-hero {position:relative; padding:34px 34px 28px; border-radius:20px; overflow:hidden; margin-bottom:8px;
  border:1px solid rgba(255,255,255,.08);
  background:radial-gradient(900px 320px at 0% 0%, rgba(45,212,167,.16), transparent 60%),
             radial-gradient(700px 300px at 100% 100%, rgba(96,165,250,.12), transparent 60%), #0D1218}
.sc-eyebrow {display:flex; align-items:center; gap:10px; font-size:.78rem; letter-spacing:.12em; text-transform:uppercase;
  color:#8B98A5; font-weight:600}
.sc-live {display:inline-flex; align-items:center; gap:6px; color:#2DD4A7; letter-spacing:.08em}
.sc-live::before {content:""; width:7px; height:7px; border-radius:50%; background:#2DD4A7; box-shadow:0 0 0 0 rgba(45,212,167,.6);
  animation:sc-pulse 2s infinite}
@keyframes sc-pulse {0% {box-shadow:0 0 0 0 rgba(45,212,167,.55)} 70% {box-shadow:0 0 0 9px rgba(45,212,167,0)} 100% {box-shadow:0 0 0 0 rgba(45,212,167,0)}}
.sc-hero h1 {font-family:'Space Grotesk','Inter',sans-serif !important; font-size:clamp(2rem,4.2vw,3.1rem) !important;
  line-height:1.05 !important; letter-spacing:-.025em !important; margin:14px 0 10px !important; padding:0 !important; font-weight:700 !important}
.sc-hero h1 .grad {background:linear-gradient(90deg,#2DD4A7,#60A5FA); -webkit-background-clip:text; background-clip:text; color:transparent}
.sc-sub {font-size:1.06rem; color:#B7C2CC; max-width:760px; line-height:1.55}
.sc-kpis {display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; margin-top:24px}
.sc-kpi {background:rgba(255,255,255,.035); border:1px solid rgba(255,255,255,.08); border-radius:14px; padding:14px 16px}
.sc-kpi .v {font-family:'Space Grotesk','Inter',sans-serif; font-size:1.75rem; font-weight:700; letter-spacing:-.01em; font-variant-numeric:tabular-nums}
.sc-kpi .k {font-size:.8rem; color:#8B98A5; margin-top:2px; line-height:1.35}
.sc-by {margin-top:18px; font-size:.86rem; color:#8B98A5}
.sc-by a {color:#E6EDF3; font-weight:600; text-decoration:none; border-bottom:1px solid rgba(230,237,243,.3)}
.sc-by a:hover {border-bottom-color:#2DD4A7}
.sc-section {margin:46px 0 14px}
.sc-section .n {font-size:.74rem; letter-spacing:.14em; text-transform:uppercase; color:#2DD4A7; font-weight:700}
.sc-section h2 {font-family:'Space Grotesk','Inter',sans-serif !important; font-size:1.65rem !important; letter-spacing:-.015em;
  margin:6px 0 4px !important; padding:0 !important}
.sc-section p {color:#9AA6B2; margin:0; font-size:.95rem; max-width:820px}
.sc-steps {display:grid; grid-template-columns:repeat(6,minmax(0,1fr)); gap:10px; counter-reset:step}
.sc-step {position:relative; background:#10161E; border:1px solid rgba(255,255,255,.08); border-radius:14px; padding:14px 14px 16px}
.sc-step::before {counter-increment:step; content:"0" counter(step); font-family:'Space Grotesk',sans-serif; font-size:.78rem;
  color:#2DD4A7; font-weight:700}
.sc-step b {display:block; font-size:1rem; margin:4px 0 4px}
.sc-step span {font-size:.82rem; color:#9AA6B2; line-height:1.45}
.sc-grid2 {display:grid; grid-template-columns:minmax(0,5fr) minmax(0,7fr); gap:18px; align-items:start}
.sc-card {background:#10161E; border:1px solid rgba(255,255,255,.08); border-radius:14px; padding:16px 18px}
.sc-card h4 {margin:0 0 10px !important; padding:0 !important; font-size:1rem !important}
.sc-list {margin:0; padding-left:0; list-style:none}
.sc-list li {padding:7px 0; border-top:1px solid rgba(255,255,255,.06); font-size:.9rem; color:#C9D3DC; line-height:1.45}
.sc-list li:first-child {border-top:none}
.sc-list li b {color:#E6EDF3}
[data-baseweb="tab-list"] {gap:2px; border-bottom:1px solid rgba(255,255,255,.08); flex-wrap:wrap}
[data-baseweb="tab"] {padding:8px 14px; border-radius:8px 8px 0 0}
[data-baseweb="tab"][aria-selected="true"] {background:rgba(45,212,167,.08)}
[data-testid="stStatusWidget"] {visibility:visible}
.phone {margin:0 auto}
@media (max-width: 1000px) {
  .sc-kpis {grid-template-columns:repeat(2,minmax(0,1fr))}
  .sc-steps {grid-template-columns:repeat(2,minmax(0,1fr))}
  .sc-grid2 {grid-template-columns:1fr}
  .sc-hero {padding:24px 20px}
}
</style>
"""


def replay_component():
    """The replay player, registered again whenever its JS or CSS changes."""
    css = (PLAYER_ASSETS / "player.css").read_text(encoding="utf-8")
    js = (PLAYER_ASSETS / "player.js").read_text(encoding="utf-8")
    return _register_replay(hashlib.sha1((css + js).encode()).hexdigest(), css, js)


@st.cache_resource(show_spinner=False)
def _register_replay(version: str, css: str, js: str):
    # ``version`` keys the cache: a deploy that changes the player re-registers it.
    return st.components.v2.component("eagle_eye_replay", css=css, js=js)


def app_static_dir() -> Path | None:
    """Folder Streamlit serves at app/static/ for this app, or None if serving is off."""
    ctx = get_script_run_ctx()
    if not ctx or not st.get_option("server.enableStaticServing"):
        return None
    return Path(ctx.main_script_path).parent / "static"


@st.cache_data(show_spinner=False)
def published_replay(static_dir: str) -> str | None:
    """Copy the showcase videos and replay data into the static folder; return the data URL."""
    runs = showcase_runs()
    try:
        urls = publish_media(SHOWCASE_DIR / "videos", Path(static_dir), [r["video"] for r in runs])
        payload = player_payload(runs, load_labels(), urls, SHOWCASE_DIR / "videos")
        return publish_payload(payload, Path(static_dir)) if payload["clips"] else None
    except OSError:
        return None


@st.cache_resource(show_spinner=False)
def showcase_runs() -> list[dict]:
    """The saved showcase runs, loaded once per process. Treat as read-only."""
    return load_runs(SHOWCASE_RUNS)


def replay_player() -> None:
    static_dir = app_static_dir()
    src = published_replay(str(static_dir)) if static_dir else None
    if src:
        replay_component()(key="replay", data={"src": src})
        return
    # Fallback when static serving is off or the folder is read-only: the
    # plain recording, without the synced overlay.
    video = SHOWCASE_DIR / "videos" / "kidnap1.mp4"
    if video.exists():
        st.video(str(video))
    st.caption("The synced replay needs `server.enableStaticServing = true` in .streamlit/config.toml.")


def heldout_summary() -> dict:
    path = PROJECT_ROOT / "docs" / "evals" / "06_heldout_scfd_qwen35-4b.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))["summary"]
    except (OSError, ValueError, KeyError):
        return {}


def count(metric: dict | None, fallback: str) -> str:
    return f"{metric['n']}/{metric['of']}" if metric and metric.get("of") else fallback


def section(number: str, title: str, lede: str = "") -> None:
    lede_html = f"<p>{lede}</p>" if lede else ""
    st.markdown(f'<div class="sc-section"><div class="n">{number}</div><h2>{title}</h2>{lede_html}</div>',
                unsafe_allow_html=True)


def showcase_hero() -> None:
    heldout = heldout_summary()
    runs = showcase_runs()
    latencies = sorted(r["stats"]["median_frame_to_decision_ms"] for r in runs
                       if r.get("stats", {}).get("median_frame_to_decision_ms"))
    median_ms = f"{latencies[len(latencies) // 2]:.0f} ms" if latencies else "n/a"
    kpis = [
        (count(heldout.get("recall"), "30/50"), "fights caught on a held-out set it never saw while being built"),
        (count(heldout.get("false_alarm_rate"), "1/50"), "false alarms on the held-out normal clips"),
        (median_ms, "median time from a frame to its risk decision, on a laptop GPU"),
        ("0", "paid APIs. Open-weight models only, and no face recognition"),
    ]
    tiles = "".join(f'<div class="sc-kpi"><div class="v">{html.escape(v)}</div><div class="k">{html.escape(k)}</div></div>'
                    for v, k in kpis)
    mode = "Lite cloud demo" if LITE_MODE else "Public demo"
    st.markdown(f"""<div class="sc-hero">
<div class="sc-eyebrow">Eagle Eye AI · v2 <span class="sc-live">{mode}</span></div>
<h1>CCTV that tells responders <span class="grad">what happened, and why.</span></h1>
<div class="sc-sub">It tracks people and their body pose, scores risky motion with rules that explain themselves, asks a
local vision model to describe the scene, and raises an alert with its evidence frame. Watch a recorded run below,
then run it yourself.</div>
<div class="sc-kpis">{tiles}</div>
<div class="sc-by">Built by <a href="{AUTHOR_URL}" target="_blank">{AUTHOR}</a> ·
<a href="{REPO_URL}" target="_blank">Source on GitHub</a> · faces pixelated in every clip</div>
</div>""", unsafe_allow_html=True)


SHOWCASE_STEPS = [
    ("Watch", "Samples 4 frames a second while the scene moves, 1 while it is still."),
    ("Detect", "YOLOv8-pose tracks each person with 17 body points."),
    ("Measure", "Rules score falls, strikes, raised hands, someone standing over a person down. Each with a reason."),
    ("Describe", "A local vision model reads frames only when risk rises. No identity guesses."),
    ("Decide", "Rules and model fuse into one risk score; crossing the line raises an incident."),
    ("Alert", "Phone, Slack, Teams or dispatch JSON, with the evidence frame and the reasons."),
]


def showcase_pipeline() -> None:
    steps = "".join(f'<div class="sc-step"><b>{html.escape(a)}</b><span>{html.escape(b)}</span></div>' for a, b in SHOWCASE_STEPS)
    st.markdown(f'<div class="sc-steps">{steps}</div>', unsafe_allow_html=True)


def showcase_alert() -> None:
    run = next((r for r in showcase_runs() if r["incidents"] and Path(r["video"]).stem == "assualt_trim"), None)
    run = run or next((r for r in showcase_runs() if r["incidents"]), None)
    if not run:
        return
    inc = run["incidents"][0]
    alert = alert_from_incident(run, inc, camera="Sidewalk camera 3")
    lines = "<br>".join(html.escape(line) for line in alert.lines())
    left, right = st.columns([5, 7], gap="large")
    with left:
        st.markdown(f"""<div class="phone"><div class="time">{html.escape(alert.raised_at[11:16] or '21:04')}</div>
<div class="push"><div class="app">ntfy · Eagle Eye</div><div class="title">{html.escape(alert.title())}</div><div>{lines}</div></div></div>""",
                    unsafe_allow_html=True)
    with right:
        frames = inc.get("evidence_frames") or []
        if frames and Path(frames[0]).exists():
            image = evidence_image(Path(frames[0]))
            peak = inc.get("peak_t", inc.get("start_t", 0))
            caption = f"The evidence frame sent with the alert · {peak:.1f} s · risk {round(inc.get('peak_score', 0))}"
            st.image(image if image is not None else frames[0], caption=caption, **FULL)
        basis = ", ".join(inc.get("basis", [])) or "rules"
        st.markdown(f"""<div class="sc-card"><ul class="sc-list">
<li><b>Same alert, every channel.</b> Phone push, Slack, Teams, Discord, email, or JSON for a dispatch (CAD) system.</li>
<li><b>Says why.</b> Decided on: {html.escape(basis)}. Every reason is listed, so a person can check it in seconds.</li>
<li><b>Never names anyone.</b> Clothing only. A trained person decides what happens next.</li>
</ul></div>""", unsafe_allow_html=True)


def showcase_limits() -> None:
    st.markdown("""<div class="sc-card"><ul class="sc-list">
<li><b>Misses are shown, not hidden.</b> The small local vision model often reads violence as ordinary; that is where most misses come from.</li>
<li><b>It cannot see what the camera cannot.</b> A theft inside a car, with no visible person, goes unflagged.</li>
<li><b>People counts are estimates.</b> Someone who bends or falls can get a second tracker id.</li>
<li><b>Not for</b> mass surveillance, predictive policing or tracking protest. An alert is an aid for a trained responder, not a finding.</li>
</ul></div>""", unsafe_allow_html=True)


# ----------------------------------------------------------- public: try it
def try_result_player(source: Path, title: str) -> None:
    """The visitor's own run, in the same replay player as the showcase."""
    run = load_run(str(source))
    if not run:
        return
    static_dir = app_static_dir()
    src = None
    if static_dir:
        try:
            src = publish_upload(run, source, static_dir, session_dir().name, title, PUBLIC_UPLOAD_MAX_S)
        except (OSError, RuntimeError, ValueError) as exc:
            st.warning(f"The synced replay is unavailable for this clip ({exc}). Results are below.")
    if src:
        replay_component()(key=f"try-{source.name}", data={"src": src})
    show_results(run, str(source), compact=bool(src))


def tab_try(settings: Settings, provider) -> None:
    """Run the full pipeline now on the visitor's own clip."""
    upload_col, note_col = st.columns([3, 2], gap="large")
    with upload_col:
        upload = st.file_uploader("Your CCTV clip", type=["mp4", "avi", "mov", "mkv"], key="try_upload")
        st.caption(f"Up to {PUBLIC_UPLOAD_MAX_MB} MB; the first {PUBLIC_UPLOAD_MAX_S} s are analysed. Upload only "
                   "footage you have the right to share. Your clip is visible only to you and is deleted within two hours.")
    with note_col:
        if provider.enabled and hasattr(provider, "probe"):
            provider.probe()  # finds a key with no credit before the card promises a model
        vision = provider.enabled and provider.available()[0]
        st.markdown(f"""<div class="sc-card"><h4>What runs on this free host</h4><ul class="sc-list">
<li><b>Detectors and body-pose tracking</b>, the risk rules and the alert logic: the same code as the recorded runs.</li>
<li><b>{"A vision model via Hugging Face" if vision else "No vision model."}</b> {"It describes frames when risk rises." if vision else
"The small CPU here cannot run one, and the rules alone catch few incidents (2 of 50 held-out fights). The recorded runs above used one on a laptop GPU."}</li>
<li><b>Smaller detectors</b> (YOLOv8n): people far from the camera are missed more often.</li>
</ul></div>""", unsafe_allow_html=True)

    target: Path | None = None
    if upload and upload.size > PUBLIC_UPLOAD_MAX_MB * 1024 * 1024:
        st.error(f"That file is over {PUBLIC_UPLOAD_MAX_MB} MB.")
    elif upload:
        target = session_dir() / "uploads" / (Path(upload.name).name.strip(" .") or "upload.mp4")
        if not target.exists() or target.stat().st_size != upload.size:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(upload.getbuffer())
        if st.button("▶ Analyze my clip", type="primary", key="try_go"):
            settings.max_seconds = PUBLIC_UPLOAD_MAX_S
            if provider.enabled and not provider.available()[0]:
                # Visitors get no account details (credit, keys); the operator sees them in the sidebar.
                st.info("The vision model is unavailable right now, so this run uses the detectors and rules alone.")
                provider = make_provider("none")
            slot = job_slot()
            if not slot.acquire(blocking=False):
                st.warning("Another visitor's clip is being analysed. Try again in a minute.")
                return
            try:
                with st.status("Analyzing: detect → measure → describe → decide", expanded=True) as status:
                    run = run_live(str(target), settings, provider, out_dir=run_location(str(target)))
                    status.update(label="Done. Your replay is below.", state="complete", expanded=False)
            except RuntimeError as exc:
                st.error(str(exc))
                return
            finally:
                slot.release()
            if run:
                st.session_state["try_last"] = {"source": str(target), "title": Path(upload.name).stem[:60] or "Your clip"}
    last = st.session_state.get("try_last")
    if last and Path(last["source"]).exists() and load_run(last["source"]):
        try_result_player(Path(last["source"]), last["title"])


def tab_saved_runs() -> None:
    """The GPU runs behind the replay, with every detail the player leaves out."""
    runs = {Path(r["video"]).stem: r for r in showcase_runs()}
    order = [stem for stem in CLIPS if stem in runs] + [stem for stem in runs if stem not in CLIPS]
    if not order:
        st.info("No saved runs are bundled with this deployment.")
        return
    stem = st.selectbox("Saved run", order, format_func=lambda s: CLIPS.get(s, s), key="saved_run")
    st.caption("Incident cards with the evidence packet (one HTML file, SHA-256 of every frame), who was here, "
               "downloads and every sampled frame. Faces pixelated.")
    run = runs[stem]
    video = SHOWCASE_DIR / "videos" / run["video"]
    show_results(run, str(video) if video.exists() else None)


def public_page(settings: Settings, provider) -> None:
    st.markdown(SHOWCASE_CSS, unsafe_allow_html=True)
    showcase_hero()

    section("01 · Watch it work", "Recorded runs, replayed as the pipeline saw them",
            "Boxes, body pose, risk and the vision model's own words appear at the moment they were produced. "
            "Pick any clip, including the ones it missed.")
    replay_player()

    section("02 · How it decides", "Six stages, every one inspectable")
    showcase_pipeline()

    section("03 · What a responder gets", "One short alert, with its evidence")
    showcase_alert()

    section("04 · Try it yourself", "Run it live, search the footage, match an alert",
            "Upload a clip and every stage runs again on this server; the result opens in the same replay player. "
            "Then search the recorded footage in plain words.")
    names = ["Analyze a clip", "Moment search", "Suspect search", "Alert match", "Saved runs in depth", "Responders",
             "Evaluation", "What changed"]
    tabs = dict(zip(names, st.tabs(names)))
    with tabs["Analyze a clip"]:
        tab_try(settings, provider)
    with tabs["Saved runs in depth"]:
        tab_saved_runs()
    with tabs["Suspect search"]:
        tab_search()
    with tabs["Moment search"]:
        tab_moments()
    with tabs["Alert match"]:
        tab_alerts()
    with tabs["Responders"]:
        tab_responders()
    with tabs["Evaluation"]:
        tab_evaluation(settings, provider)
    with tabs["What changed"]:
        tab_changes()

    section("05 · Limits", "What it does not do")
    showcase_limits()


def hero() -> None:
    pills = ["Open-weight models", "Held out: 30/50 fights, 1/50 false alarms", "Evidence frame on every alert",
             "Responder alerts", "No face recognition"]
    if PUBLIC_MODE:
        pills.insert(0, "Lite cloud demo · faces pixelated" if LITE_MODE else "Public demo · faces pixelated")
    st.markdown(f"""<div class="hero"><h1>🦅 Eagle Eye AI</h1>
<div class="tag">CCTV that tells first responders <b>what</b> happened, <b>where</b> and <b>why</b>, then lets them find the person or the moment in plain words.</div>
<div>{''.join(f'<span class="pill{" live" if i == 0 else ""}">{p}</span>' for i, p in enumerate(pills))}</div>
<div class="by">Built by <a href="{AUTHOR_URL}" target="_blank">{AUTHOR}</a> · v2</div></div>""", unsafe_allow_html=True)


def footer() -> None:
    models = ("This host: YOLOv8n and YOLOv8n-pose (AGPL-3.0), MiniLM. Recorded runs: Qwen 3.5 4B, SigLIP 2, "
              "Marqo-FashionSigLIP, OSNet, Qdrant" if LITE_MODE else
              "YOLOv8 (AGPL-3.0), Qwen, SigLIP 2, Marqo-FashionSigLIP, OSNet, MiniLM, Qdrant")
    st.markdown(f"""<div class="footer">Eagle Eye AI v2 · built by <a href="{AUTHOR_URL}" target="_blank">{AUTHOR}</a> ·
{models} · {DISCLAIMER}
See <a href="{REPO_URL.replace('/tree/', '/blob/')}/docs/RESPONSIBLE_USE.md" target="_blank">licences and rules of use</a>.</div>""", unsafe_allow_html=True)


def main() -> None:
    settings, provider = sidebar()
    if PUBLIC_MODE:
        public_page(settings, provider)
        footer()
        return
    hero()
    names = ["Start here", "Analyze", "Responders", "Suspect search", "Moment search", "Alert match", "Evaluation", "What changed"]
    tabs = dict(zip(names, st.tabs(names)))
    with tabs["Start here"]:
        replay_player()
        tab_overview()
    with tabs["Analyze"]:
        tab_analyze(settings, provider)
    with tabs["Responders"]:
        tab_responders()
    with tabs["Suspect search"]:
        tab_search()
    with tabs["Moment search"]:
        tab_moments()
    with tabs["Alert match"]:
        tab_alerts()
    with tabs["Evaluation"]:
        tab_evaluation(settings, provider)
    with tabs["What changed"]:
        tab_changes()
    footer()


main()
