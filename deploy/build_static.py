"""Build the static showcase site (a free Hugging Face static Space).

Everything on the page comes from files in this repo: the pixelated showcase
runs and videos, the evaluation JSON, the pre-computed search results
(``deploy/static_search.py``) and an evidence packet generated here from the
pixelated run. Nothing is typed in by hand except the prose.

Usage:
    python deploy/build_static.py               # writes deploy/static_site/
    python deploy/build_static.py --out DIR
"""
from __future__ import annotations

import argparse
import html
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eagleeye.config import AUTHOR, AUTHOR_URL, SHOWCASE_DIR, SHOWCASE_RUNS  # noqa: E402
from eagleeye.notify import DISCLAIMER, alert_from_incident  # noqa: E402
from eagleeye.packet import evidence_packet  # noqa: E402
from eagleeye.pipeline import load_runs  # noqa: E402

REPO_URL = "https://github.com/ghantapavan93/Eagle-Eye-AI/tree/v2"
V1_URL = "https://github.com/ghantapavan93/Eagle-Eye-AI"
EVALS = ROOT / "docs" / "evals"
SEARCH = ROOT / "deploy" / "static_search.json"
LABELS = ROOT / "data" / "labels.json"

e = html.escape
HIDDEN_QUERIES = {"a busy street with many people walking"}  # results are crowd mosaic after redaction


# ---------------------------------------------------------------- helpers
def clock(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def rel(path: str) -> str:
    """Showcase-relative path (runs/<name>/frames/x.jpg) from any stored form."""
    text = str(path).replace("\\", "/")
    for marker in ("/showcase/", "showcase/"):
        if marker in text:
            return text.split(marker, 1)[1]
    return text


class Assets:
    """Copies only the files the page references into the site folder."""

    def __init__(self, out: Path) -> None:
        self.out = out
        self.copied: set[str] = set()

    def image(self, path: str) -> str:
        source_rel = rel(path)
        source = SHOWCASE_DIR / source_rel
        if not source.exists():
            raise FileNotFoundError(f"Referenced image missing from the showcase: {source}")
        target_rel = "img/" + source_rel.removeprefix("runs/").replace(" ", "_").replace("(", "").replace(")", "")
        if target_rel not in self.copied:
            target = self.out / target_rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            self.copied.add(target_rel)
        return target_rel

    def video(self, name: str) -> str:
        source = SHOWCASE_DIR / "videos" / name
        target_rel = "video/" + name.replace(" ", "_").replace("(", "").replace(")", "")
        target = self.out / target_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        self.copied.add(target_rel)
        return target_rel


def load_eval(name: str) -> dict:
    return json.loads((EVALS / name).read_text(encoding="utf-8"))["summary"]


SEVERITY_COLOURS = {"low": "#5b8def", "elevated": "#f0a020", "high": "#f05a28", "critical": "#e0245e"}


def badge(severity: str) -> str:
    colour = SEVERITY_COLOURS.get(severity, "#667085")
    return f'<span class="badge" style="--c:{colour}">{e(severity.upper())}</span>'


def chips(items) -> str:
    return "".join(f'<span class="chip">{e(str(i).replace("_", " "))}</span>' for i in items)


# ---------------------------------------------------------------- sections
def section_results(final: dict, heldout: dict, rules_only: dict) -> str:
    c = heldout["confusion"]
    rc = rules_only["confusion"]
    fc = final["confusion"]
    tiles = [
        (f"{c['tp']}/{c['tp'] + c['fn']}", "real fights flagged", "held-out set the system never saw while being built"),
        (f"{c['fp']}/{c['fp'] + c['tn']}", "false alarms", "normal clips from the same held-out set"),
        (f"{heldout['precision']['n']}/{heldout['precision']['of']}", "alerts were real", "precision of what it did raise"),
        (f"{rc['tp']}/{rc['tp'] + rc['fn']}", "with rules alone", "same set, detector rules without the vision model"),
    ]
    tiles_html = "".join(
        f'<div class="tile"><div class="tile-num">{e(n)}</div><div class="tile-label">{e(l)}</div>'
        f'<div class="tile-note">{e(note)}</div></div>' for n, l, note in tiles)
    return f"""
<section id="results">
  <div class="eyebrow">Measured, not claimed</div>
  <h2>Results on clips it had never seen</h2>
  <p class="lede">Held-out test: 100 clips from the public Smart-City CCTV Fight Dataset (50 fights, 50 normal),
  picked with a fixed seed and kept out of every design decision. Open vision model <code>qwen3.5:4b</code>
  running locally.</p>
  <div class="tiles">{tiles_html}</div>
  <div class="note">
    <strong>Read before quoting.</strong> It misses {c['fn']} of 50 fights, mostly short scuffles in crowds.
    On the 10 hackathon clips shown below it raised {fc['tp']} of {fc['tp'] + fc['fn']} labelled incidents and
    {fc['fp']} false alarms on {fc['fp'] + fc['tn']} normal clips: those clips are very short and low-resolution.
    Median time from a frame to a flag with the vision model: {heldout['median_frame_to_flag_ms'] / 1000:.1f} s
    on a laptop GPU; rule-only flags arrive in about {rules_only['median_frame_to_flag_ms']:.0f} ms.
  </div>
</section>"""


def section_how() -> str:
    steps = [
        ("Sample", "Reads 4 frames a second while the scene moves, 1 a second while it is still."),
        ("Detect and track", "YOLOv8-pose finds people and their joints; ByteTrack keeps ids; YOLO-World looks for weapons."),
        ("Score", "Rules turn motion into a 0-100 risk score with a reason for every point: a fall, a strike, a grab."),
        ("Describe", "Only when the score passes a gate, an open vision model (Qwen) describes three frames as JSON."),
        ("Decide and alert", "The rules decide, the model explains. High alerts need detector evidence. Responders are notified."),
    ]
    items = "".join(f'<li><span class="step-n">{i}</span><h3>{e(t)}</h3><p>{e(d)}</p></li>'
                    for i, (t, d) in enumerate(steps, 1))
    return f"""
<section id="how">
  <div class="eyebrow">Pipeline</div>
  <h2>Detect, measure, then describe</h2>
  <ol class="steps">{items}</ol>
</section>"""


def clip_card(run: dict, label: dict, assets: Assets) -> str:
    name = run["video"]
    stem = Path(name).stem
    stats = run["stats"]
    incidents = run.get("incidents", [])
    frames = run.get("frames", [])
    poster_path = (incidents[0]["evidence_frames"][0] if incidents
                   else frames[len(frames) // 2]["image_path"] if frames else "")
    poster = assets.image(poster_path) if poster_path else ""
    video = assets.video(name)

    expected = label.get("incident")
    if incidents:
        status = "caught" if expected else "false alarm"
    else:
        status = "missed" if expected else "correctly quiet"
    status_class = {"caught": "ok", "correctly quiet": "ok", "missed": "miss", "false alarm": "miss"}[status]
    truth = "Labelled incident" if expected else "Labelled normal"

    body = []
    for incident in incidents:
        evidence = "".join(f'<img loading="lazy" src="{assets.image(p)}" alt="Evidence frame, faces pixelated">'
                           for p in incident.get("evidence_frames", [])[:2])
        reasons = "".join(f"<li>{e(r)}</li>" for r in incident.get("reasons", [])[:4])
        body.append(f"""
      <div class="incident">
        <div class="incident-head">{badge(incident['severity'])}
          <span>Incident {incident['id']} · {clock(incident['start_t'])}-{clock(incident['end_t'])}
          · risk {incident['peak_score']:.0f}/100 · basis {e(', '.join(incident.get('basis', [])))}</span></div>
        <div class="chips">{chips(incident.get('categories', []))}</div>
        <p class="seen">“{e(incident.get('summary') or 'No description.')}”</p>
        <ul class="reasons">{reasons}</ul>
        <div class="evidence">{evidence}</div>
      </div>""")
    if not incidents:
        text = ("No incident raised. The labels say something happened here, so this is a miss."
                if expected else "No incident raised, which is right for this clip.")
        body.append(f'<p class="quiet">{e(text)}</p>')

    return f"""
    <article class="clip">
      <video controls muted playsinline preload="none" poster="{poster}" src="{video}"></video>
      <div class="clip-body">
        <div class="clip-head"><h3>{e(stem)}</h3><span class="status {status_class}">{e(status)}</span></div>
        <div class="meta">{e(truth)} · {stats['duration_s']:.1f} s · {stats['frames_sampled']} frames read
          · {stats['unique_people']} people · {stats['median_frame_to_decision_ms']:.0f} ms per frame</div>
        {''.join(body)}
      </div>
    </article>"""


def section_clips(runs: list[dict], labels: dict, assets: Assets) -> str:
    def order(run):
        label = labels.get(Path(run["video"]).stem, {})
        return (0 if run.get("incidents") else 1 if label.get("incident") else 2, run["video"])

    cards = "".join(clip_card(r, labels.get(Path(r["video"]).stem, {}), assets) for r in sorted(runs, key=order))
    return f"""
<section id="clips">
  <div class="eyebrow">The hackathon recordings</div>
  <h2>Every sample clip, with what the system decided</h2>
  <p class="lede">Saved runs from the real app. Faces are pixelated automatically in the videos and frames,
  then checked by eye; close-up shots are heavily blurred on purpose. Misses are shown as misses.</p>
  <div class="clips">{cards}</div>
</section>"""


def section_search(search: dict, assets: Assets) -> str:
    def thumbs(results, kind):
        cells = []
        for r in results:
            score = r.get("similarity", r.get("score", r.get("match")))
            caption = f"{Path(r['video']).stem} · {clock(r['t'])}" if "t" in r else Path(r["video"]).stem
            extra = f"<span>{e(r['description'][:70])}</span>" if kind == "people" and r.get("description") else ""
            cells.append(f'<figure><img loading="lazy" src="{assets.image(r["path"])}" alt="Search result, faces pixelated">'
                         f'<figcaption><b>{e(caption)}</b><span>score {score:.2f}</span>{extra}</figcaption></figure>')
        return "".join(cells)

    blocks = []
    # Crowd frames and person crops are mostly pixelation once redacted, so the
    # page shows the moment queries whose results stay readable, and describes
    # suspect search in words instead of showing mosaic thumbnails.
    for q in search.get("moments", []):
        if q["query"] in HIDDEN_QUERIES:
            continue
        blocks.append(f'<div class="query"><div class="prompt"><span>Moment search</span>{e(q["query"])}</div>'
                      f'<div class="thumbs">{thumbs(q["results"], "moments")}</div></div>')
    people = [q["query"] for q in search.get("people", [])]
    if people:
        examples = ", ".join(f"“{e(p)}”" for p in people)
        blocks.append(f'<div class="query"><div class="prompt"><span>Suspect search</span>{examples}</div>'
                      '<p class="small">Ranks every person crop by look (FashionSigLIP), garment colour and the '
                      'model\'s description, or by a photo you upload. Results are pictures of people, so they '
                      'are shown only in the app, not on this public page.</p></div>')
    alerts = []
    for q in search.get("alerts", []):
        rows = "".join(f'<li><b>{e(Path(r["video"]).stem)}</b> incident {r["incident_id"]}: match {r["match"]:.2f}'
                       f' · shared: {e(", ".join(r["shared_categories"]) or "none")}</li>' for r in q["results"])
        alerts.append(f'<div class="query"><div class="prompt"><span>Alert match</span>{e(q["query"])}</div>'
                      f'<ol class="alert-hits">{rows}</ol></div>')
    return f"""
<section id="search">
  <div class="eyebrow">Typed prompts</div>
  <h2>Ask the footage a question</h2>
  <p class="lede">These are real results, computed by the app's own search code over these saved runs
  (SigLIP 2 for moments, FashionSigLIP plus colours and descriptions for people, Qdrant as the index).
  In the full app you type any prompt or upload a photo.</p>
  {''.join(blocks)}{''.join(alerts)}
  <p class="small">Scores are relative within one query, not probabilities. A high score is a lead to check, not an identification.</p>
</section>"""


def section_responders(run: dict, incident: dict, assets: Assets) -> str:
    alert = alert_from_incident(run, incident)
    lines = "".join(f"<div>{e(line)}</div>" for line in alert.lines())
    frame = assets.image(incident["evidence_frames"][0])
    channels = [
        ("Phone push", "ntfy app on Android or iPhone, self-hostable"),
        ("Team chat", "Slack, Microsoft Teams or Discord webhooks"),
        ("Email", "SMTP over TLS, evidence frame attached"),
        ("Dispatch systems", "Plain JSON webhook for CAD or a SOC"),
    ]
    channel_html = "".join(f"<li><b>{e(t)}</b><span>{e(d)}</span></li>" for t, d in channels)
    return f"""
<section id="responders">
  <div class="eyebrow">For police and first responders</div>
  <h2>An alert they can act on, and evidence they can check</h2>
  <div class="split">
    <div class="phone" aria-label="Example push notification">
      <div class="phone-top">12:41 · Eagle Eye</div>
      <div class="push">
        <img src="{frame}" alt="Evidence frame, faces pixelated">
        <div class="push-title">{e(alert.title())}</div>
        <div class="push-lines">{lines}</div>
      </div>
    </div>
    <div>
      <ul class="channels">{channel_html}</ul>
      <ul class="facts">
        <li><b>Only what matters.</b> Automatic alerts go out at <i>high</i> severity or above, again if an incident escalates, and never twice for the same incident.</li>
        <li><b>Human in charge.</b> An operator can send any incident by hand. Every send is logged with time, channel and result.</li>
        <li><b>Evidence packet.</b> One HTML file per incident: frames, reasons, settings, models, and a SHA-256 fingerprint of the video and of each frame, so a copy can be checked against the original.
          <a href="packet.html">Open an example packet</a>.</li>
        <li><b>Runs next to the cameras.</b> <code>python -m eagleeye.watch rtsp://… --camera "Lobby" --forever</code>, no browser needed.</li>
      </ul>
      <p class="disclaimer">Every alert ends with: “{e(DISCLAIMER)}”</p>
    </div>
  </div>
</section>"""


V1_V2 = [
    ("Person detection", "YOLOv8 file in the repo but never loaded", "YOLOv8-pose with tracking ids, plus YOLO-World for weapons"),
    ("How it decides", "10-word keyword list over captions; “gun” matched “begun”; negations flagged", "Body-motion rules with a reason per point; the vision model explains, the rules decide"),
    ("Speed", "Offline batch with a 120 s sleep before it starts", "Live webcam or RTSP; per-frame latency measured"),
    ("Evidence", "No boxes, no frames in the dashboard", "Boxes, ids, timestamps, evidence frames, a signed-hash evidence packet"),
    ("Search", "One hard-coded description, wrong CSV column", "Typed moment search, suspect search by text or photo, alert matching"),
    ("Alerts", "None", "Phone push, Slack, Teams, Discord, email, JSON for dispatch, with an audit log"),
    ("Accuracy", "“90%+ precision” with no test", "Held-out test: 30/50 fights, 1/50 false alarms, every number with its counts"),
    ("Privacy and models", "Paid API; no redaction", "Open models only, runs on a laptop; faces pixelated for sharing"),
    ("Does it run", "main.py crashed on start", "One-command setup, 86 automated tests"),
]


def section_v1v2() -> str:
    rows = "".join(f"<tr><th>{e(a)}</th><td>{e(b)}</td><td>{e(c)}</td></tr>" for a, b, c in V1_V2)
    return f"""
<section id="v2">
  <div class="eyebrow">What changed</div>
  <h2>Hackathon v1 to v2</h2>
  <p class="lede">v1 was built in a weekend at GradInnoHack 2025. Each v1 entry below was checked by reading its code;
  see <a href="{REPO_URL}/docs/GAP_ANALYSIS.md">the full gap analysis</a>.</p>
  <div class="table-wrap"><table class="compare">
    <thead><tr><th></th><th>v1 (hackathon)</th><th>v2 (this)</th></tr></thead>
    <tbody>{rows}</tbody></table></div>
</section>"""


def section_responsible() -> str:
    return f"""
<section id="responsible">
  <div class="eyebrow">Responsible use</div>
  <h2>A decision aid, not a verdict</h2>
  <ul class="facts two">
    <li><b>People decide.</b> It flags footage for a trained person to check. An alert is not a finding of a crime.</li>
    <li><b>No identity guessing.</b> The model may describe clothing only; the prompt forbids guessing race, ethnicity or who someone is. No face recognition.</li>
    <li><b>Privacy by default.</b> Faces are pixelated in everything shared here. Redaction is automatic and can miss someone.</li>
    <li><b>Out of scope.</b> Not for mass surveillance, predictive policing or tracking protest. See <a href="{REPO_URL}/docs/RESPONSIBLE_USE.md">RESPONSIBLE_USE.md</a>.</li>
  </ul>
</section>"""


# ---------------------------------------------------------------- page
CSS = """
:root{--bg:#0b0f14;--panel:#121821;--panel2:#18202b;--line:#243041;--text:#e7edf4;--muted:#93a1b3;--accent:#00b386;--accent2:#33d6a6;}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--text);font:16px/1.6 Inter,system-ui,-apple-system,Segoe UI,sans-serif}
a{color:var(--accent2)}code{font:13px/1.4 ui-monospace,Consolas,monospace;background:#0f151d;border:1px solid var(--line);padding:1px 6px;border-radius:6px}
h1,h2,h3{font-family:'Space Grotesk',Inter,sans-serif;letter-spacing:-.01em;margin:0}
h2{font-size:clamp(26px,3.4vw,38px);margin:6px 0 12px}h3{font-size:17px}
.wrap{max-width:1160px;margin:0 auto;padding:0 22px}
nav{position:sticky;top:0;z-index:5;background:rgba(11,15,20,.86);backdrop-filter:blur(10px);border-bottom:1px solid var(--line)}
nav .wrap{display:flex;align-items:center;gap:22px;height:58px}
.logo{font:700 18px 'Space Grotesk',sans-serif;color:var(--text);text-decoration:none;display:flex;gap:8px;align-items:center}
.logo i{width:10px;height:10px;border-radius:50%;background:var(--accent);box-shadow:0 0 12px var(--accent)}
nav .links{display:flex;gap:18px;margin-left:auto;font-size:14px}nav .links a{color:var(--muted);text-decoration:none}nav .links a:hover{color:var(--text)}
header.hero{padding:84px 0 56px;background:radial-gradient(900px 420px at 15% 0%,rgba(0,179,134,.18),transparent 60%),radial-gradient(700px 380px at 95% 10%,rgba(91,141,239,.12),transparent 60%)}
.hero h1{font-size:clamp(36px,5.6vw,64px);line-height:1.05;max-width:900px}
.hero h1 span{color:var(--accent2)}
.hero p{color:var(--muted);font-size:19px;max-width:720px;margin:20px 0 28px}
.byline{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:26px;color:var(--muted);font-size:14px}
.pill{border:1px solid var(--line);background:var(--panel);border-radius:999px;padding:5px 12px;font-size:13px;color:var(--text)}
.pill b{color:var(--accent2)}
.cta{display:flex;gap:12px;flex-wrap:wrap}
.btn{display:inline-block;padding:11px 18px;border-radius:10px;font-weight:600;text-decoration:none;border:1px solid var(--line);color:var(--text);background:var(--panel)}
.btn.primary{background:var(--accent);border-color:var(--accent);color:#04140f}
.banner{margin-top:30px;font-size:14px;color:var(--muted);border-left:3px solid var(--accent);padding:4px 0 4px 12px}
section{padding:64px 0;border-top:1px solid var(--line)}
.eyebrow{color:var(--accent2);font:600 12px/1 Inter,sans-serif;letter-spacing:.14em;text-transform:uppercase}
.lede{color:var(--muted);max-width:780px;margin:0 0 26px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px}
.tile{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:20px}
.tile-num{font:700 40px/1 'Space Grotesk',sans-serif;color:var(--accent2)}
.tile:last-child .tile-num{color:var(--muted)}
.tile-label{font-weight:600;margin-top:8px}.tile-note{color:var(--muted);font-size:13px;margin-top:4px}
.note{margin-top:18px;background:var(--panel2);border:1px solid var(--line);border-radius:12px;padding:14px 16px;color:var(--muted);font-size:14px}
.note strong{color:var(--text)}
.steps{list-style:none;padding:0;margin:0;display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;counter-reset:s}
.steps li{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px;position:relative}
.steps p{color:var(--muted);font-size:14px;margin:6px 0 0}
.step-n{display:inline-grid;place-items:center;width:26px;height:26px;border-radius:8px;background:rgba(0,179,134,.15);color:var(--accent2);font-weight:700;font-size:13px;margin-bottom:10px}
.clips{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:16px}
.clip{background:var(--panel);border:1px solid var(--line);border-radius:14px;overflow:hidden;display:flex;flex-direction:column}
.clip video{width:100%;aspect-ratio:16/9;background:#000;display:block;object-fit:contain}
.clip-body{padding:14px 16px 16px}
.clip-head{display:flex;justify-content:space-between;align-items:center;gap:10px}
.status{font-size:12px;font-weight:700;padding:3px 9px;border-radius:999px;text-transform:uppercase;letter-spacing:.04em}
.status.ok{background:rgba(0,179,134,.16);color:var(--accent2)}.status.miss{background:rgba(240,160,32,.14);color:#f3b44a}
.meta{color:var(--muted);font-size:12.5px;margin:4px 0 10px}
.incident{border-top:1px solid var(--line);padding-top:10px}
.incident-head{display:flex;gap:8px;align-items:center;flex-wrap:wrap;font-size:13px;color:var(--muted)}
.badge{background:var(--c);color:#0b0f14;font-weight:800;font-size:11px;padding:2px 8px;border-radius:6px;letter-spacing:.05em}
.chips{margin:8px 0}.chip{display:inline-block;font-size:12px;border:1px solid var(--line);border-radius:999px;padding:2px 9px;margin:0 6px 6px 0;color:var(--text);background:var(--panel2)}
.seen{font-style:italic;margin:4px 0 6px;font-size:14.5px}
.reasons{margin:0 0 10px;padding-left:18px;color:var(--muted);font-size:13px}
.evidence{display:grid;grid-template-columns:1fr 1fr;gap:8px}.evidence img{width:100%;border-radius:8px;border:1px solid var(--line)}
.quiet{color:var(--muted);font-size:14px;margin:6px 0 0}
.query{margin:0 0 26px}
.prompt{display:flex;gap:12px;align-items:center;font:600 18px 'Space Grotesk',sans-serif;margin-bottom:10px;flex-wrap:wrap}
.prompt span{font:600 11px Inter,sans-serif;letter-spacing:.1em;text-transform:uppercase;color:var(--accent2);border:1px solid rgba(0,179,134,.4);border-radius:6px;padding:3px 7px}
.thumbs{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
.thumbs figure{margin:0;background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden}
.thumbs img{width:100%;aspect-ratio:16/10;object-fit:cover;display:block}
.thumbs.people img{aspect-ratio:3/4;object-fit:contain;background:#0a0e13}
.thumbs figcaption{padding:7px 9px;font-size:12px;color:var(--muted);display:flex;flex-direction:column;gap:2px}
.thumbs figcaption b{color:var(--text);font-weight:600}
.alert-hits{color:var(--muted);margin:0;padding-left:20px}.alert-hits b{color:var(--text)}
.small{color:var(--muted);font-size:13px}
.split{display:grid;grid-template-columns:360px 1fr;gap:34px;align-items:start}
.phone{background:#05080b;border:1px solid var(--line);border-radius:34px;padding:16px 14px 22px;box-shadow:0 20px 60px rgba(0,0,0,.45)}
.phone-top{text-align:center;color:var(--muted);font-size:12px;margin-bottom:12px}
.push{background:#1b2430;border-radius:16px;padding:12px;font-size:13px}
.push img{width:100%;border-radius:10px;margin-bottom:8px}
.push-title{font-weight:700;margin-bottom:6px}.push-lines{color:#c3cdd9;display:flex;flex-direction:column;gap:4px;word-break:break-word}
.channels{list-style:none;padding:0;margin:0 0 18px;display:grid;grid-template-columns:1fr 1fr;gap:10px}
.channels li{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:12px 14px;display:flex;flex-direction:column}
.channels span{color:var(--muted);font-size:13px}
.facts{list-style:none;padding:0;margin:0;display:flex;flex-direction:column;gap:12px;color:var(--muted)}
.facts b{color:var(--text)}.facts.two{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.facts.two li{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
.disclaimer{margin-top:16px;color:var(--text);font-weight:600}
.table-wrap{overflow-x:auto;border:1px solid var(--line);border-radius:14px}
.compare{width:100%;border-collapse:collapse;font-size:14.5px;min-width:720px}
.compare th,.compare td{padding:12px 16px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
.compare thead th{background:var(--panel2);font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted)}
.compare tbody th{width:170px;color:var(--text)}.compare td:nth-child(2){color:var(--muted)}
.compare td:nth-child(3){color:var(--text)}.compare tbody tr:last-child>*{border-bottom:0}
footer{border-top:1px solid var(--line);padding:30px 0 50px;color:var(--muted);font-size:14px}
footer .wrap{display:flex;justify-content:space-between;gap:20px;flex-wrap:wrap}
@media (max-width:860px){.split{grid-template-columns:1fr}.thumbs{grid-template-columns:repeat(2,1fr)}.facts.two{grid-template-columns:1fr}nav .links a:not(.gh){display:none}.channels{grid-template-columns:1fr}}
"""


def page(sections: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Eagle Eye AI · {e(AUTHOR)}</title>
<meta name="description" content="Open-model CCTV incident triage that flags fights, falls and grabs, explains why, and alerts first responders. Built by {e(AUTHOR)}.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&family=Space+Grotesk:wght@600;700&display=swap" rel="stylesheet">
<style>{CSS}</style></head>
<body>
<nav><div class="wrap"><a class="logo" href="#"><i></i>Eagle Eye AI</a>
  <div class="links"><a href="#results">Results</a><a href="#clips">Clips</a><a href="#search">Search</a>
  <a href="#responders">Responders</a><a href="#v2">v1 → v2</a><a class="gh" href="{REPO_URL}">GitHub</a></div></div></nav>
<header class="hero"><div class="wrap">
  <div class="byline"><span class="pill">Built by <b><a href="{e(AUTHOR_URL)}" style="color:inherit;text-decoration:none">{e(AUTHOR)}</a></b></span>
    <span class="pill">Open models only</span><span class="pill">v2 · rebuilt from GradInnoHack 2025</span></div>
  <h1>CCTV that tells responders <span>what happened, where, and why.</span></h1>
  <p>Eagle Eye AI watches video for fights, falls, grabs and kidnapping attempts, explains every flag in plain words,
  lets you search footage by typing, and sends police and first responders an alert they can verify.</p>
  <div class="cta"><a class="btn primary" href="#clips">See the clips</a><a class="btn" href="#results">See the results</a>
    <a class="btn" href="{REPO_URL}">Code on GitHub</a></div>
  <div class="banner">This page shows saved runs from the real app; nothing runs live here.
  The full app (upload, live cameras, any prompt) runs from the GitHub repo with one command.</div>
</div></header>
<main class="wrap">{sections}</main>
<footer><div class="wrap">
  <div>Eagle Eye AI v2 · built by <a href="{e(AUTHOR_URL)}">{e(AUTHOR)}</a> · code licensed AGPL-3.0</div>
  <div>Sample clips from the GradInnoHack 2025 repo, faces pixelated. <a href="{V1_URL}">Original v1</a></div>
</div></footer>
</body></html>"""


SPACE_README = """---
title: Eagle Eye AI
emoji: 🦅
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
pinned: true
license: agpl-3.0
short_description: Open-model CCTV alerts and search for first responders
---

Static showcase of Eagle Eye AI v2 by {author}. Saved runs from the real app,
faces pixelated. Code: {repo}
"""


def build(out: Path) -> Path:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    assets = Assets(out)

    runs = load_runs(SHOWCASE_RUNS)
    if not runs:
        raise SystemExit(f"No showcase runs in {SHOWCASE_RUNS}; run python -m eagleeye.showcase first.")
    labels = {k: v for k, v in json.loads(LABELS.read_text(encoding="utf-8")).items() if not k.startswith("_")}
    search = json.loads(SEARCH.read_text(encoding="utf-8")) if SEARCH.exists() else {}
    if not search:
        print("No deploy/static_search.json; the search section will be empty. Run deploy/static_search.py.")

    lead = max((r for r in runs if r.get("incidents")), key=lambda r: r["incidents"][0]["peak_score"])
    lead_incident = lead["incidents"][0]

    sections = "".join([
        section_results(load_eval("04_final_qwen35-4b.json"), load_eval("06_heldout_scfd_qwen35-4b.json"),
                        load_eval("07_heldout_scfd_detector_only.json")),
        section_how(),
        section_clips(runs, labels, assets),
        section_search(search, assets),
        section_responders(lead, lead_incident, assets),
        section_v1v2(),
        section_responsible(),
    ])
    (out / "index.html").write_text(page(sections), encoding="utf-8")
    # Packet built from the pixelated run, so its frames and hashes are the shareable copies.
    (out / "packet.html").write_text(evidence_packet(lead, lead_incident, author=AUTHOR), encoding="utf-8")
    (out / "README.md").write_text(SPACE_README.format(author=AUTHOR, repo=REPO_URL), encoding="utf-8")

    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"Built {out} : {len(list(out.rglob('*.*')))} files, {size / 1e6:.1f} MB")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "deploy" / "static_site")
    build(parser.parse_args().out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
