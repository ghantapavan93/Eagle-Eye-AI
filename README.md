# Eagle Eye AI v2

**CCTV intelligence for first responders, built only on open models, on one laptop GPU.**
v2 by [Pavankalyan Ghanta](https://github.com/ghantapavan93).

Eagle Eye watches video (files, webcams, RTSP), flags assaults, falls, snatchings
and kidnappings with the evidence frame and the measurable reasons behind each
alert, and lets a responder search all footage for a person (by words or photo)
or a moment ("a person lying on the ground"). No paid API; no footage leaves the
machine. It rebuilds the GradInnoHack 2025 Eagle Eye AI prototype so that it does
what that README claimed, and measures it.

| | |
|---|---|
| Detect | YOLOv8-pose + ByteTrack (17 body points per person), YOLOv8 objects, YOLO-World for guns |
| Measure | 11 explainable rules: falls from torso angle, strikes, hands up, standing over someone down, running, loitering… |
| Describe | qwen3.5:4b via Ollama, only when risk rises, JSON output, no identity/race/age guesses |
| Decide | Written-down fusion; each alert shows its basis (rules, rules + model, model only) |
| Find | Marqo-FashionSigLIP (people), SigLIP 2 (moments), OSNet (re-ID), Qdrant on disk |
| Alert | Phone push (ntfy), Slack, Teams, Discord, email with the evidence frame, or JSON into a dispatch system; evidence packets with SHA-256 hashes; audit log |

## Results, with counts

**Held-out test** on footage never seen while building: 50 fight + 50 non-fight
CCTV clips from the [Surveillance Camera Fight Dataset](https://github.com/seymanurakti/fight-detection-surv-dataset)
(MIT), fixed sample, code frozen before the run.

| Setup | Fights caught | False alarms | Precision |
|---|---|---|---|
| Detectors + rules only | 2/50 (4%) | 0/50 | 2/2 |
| Open stack + qwen3.5:4b (default) | 30/50 (60%) | 1/50 (2%) | 30/31 |

**The 10 hackathon clips** (8 incidents, 2 normal; looked at while building, so a
regression check):

| Setup | Incidents caught | False alarms on normal clips |
|---|---|---|
| v2 before the open-model upgrade (YOLOv8 boxes + qwen3.5:4b) | 2/8 | 0/2 |
| Open stack, no vision model (detectors + rules) | 0/8 | 0/2 |
| Open stack + qwen3.5:4b (default) | 2/8 | 0/2 |

Short, fight-dense clips are caught far more often than long, low-quality footage
with a brief incident. Search does better than alerting there: moment search for
"a person lying on the ground" returns the victims in three hackathon clips first,
two of which alerting scored 0. Details, and every rule changed after looking at a
run: [docs/OPEN_MODELS.md](docs/OPEN_MODELS.md).

## For responders

When an incident reaches the alert level, Eagle Eye sends a short alert: what,
where (camera), when, why, and an evidence frame, marked "AI-flagged. Verify on
the footage before acting." An operator can also send any incident by hand.

```powershell
$env:EAGLE_EYE_NTFY_TOPIC = "your-private-topic"          # phone push (ntfy app)
$env:EAGLE_EYE_WEBHOOK_URL = "https://hooks.slack.com/..."  # or Teams, Discord, any JSON endpoint
$env:EAGLE_EYE_NOTIFY_MIN_SEVERITY = "high"                 # automatic sends at high and critical
python -m eagleeye.watch rtsp://camera.local/stream1 --camera "Library north door" --forever
```

`eagleeye.watch` runs without a browser next to the cameras; `--dry-run` prints
alerts instead of sending. Each incident is sent once per severity, so an
escalation from high to critical goes out again. Every send is logged in
`runs/dispatch_log.jsonl`. Each incident card has an **Evidence packet** button:
one HTML file with the frames embedded, the reasons, the model's words, the
settings, and a SHA-256 of the source video and of every frame
([example](docs/sample-evidence-packet.html)).

A public ntfy topic can be read by anyone who knows its name, so images are only
attached to ntfy when `EAGLE_EYE_NTFY_ATTACH_IMAGE=1` (use it on a private server).

## Run it

```powershell
.\setup.ps1
```

Creates `.venv`, installs CUDA PyTorch if an NVIDIA GPU is present, installs
requirements, pulls `qwen3.5:4b` if [Ollama](https://ollama.com) is installed, runs
the tests, and opens the app. Weights download on first use: YOLO into `models/`,
FashionSigLIP and SigLIP 2 from Hugging Face (~1.6 GB together). Without Ollama the
app still runs detectors, rules and search.

Manual route:

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\streamlit run app.py
```

Vision model, pick one in the sidebar:

| Provider | Setup | Notes |
|---|---|---|
| Local (default) | `ollama pull qwen3.5:4b` | Free, private, ~7-17 s per description on a 6 GB laptop GPU |
| Hugging Face | `HF_TOKEN` | Open VLMs (default Qwen2.5-VL-7B) on Inference Providers; for hosts with no GPU; frames leave the machine |
| OpenAI | `OPENAI_API_KEY` or paste in sidebar | `gpt-4o-mini`, as in the hackathon build |
| None | nothing | Detectors, rules and search only |

The app opens on **Start here**: what it does, the measured numbers, and a
one-minute tour.

See [docs/GAP_ANALYSIS.md](docs/GAP_ANALYSIS.md) for each hackathon claim, what the
old code did, and what changed, and [docs/OPEN_MODELS.md](docs/OPEN_MODELS.md) for
model choices, licences, and what we took from
[Lookout](https://github.com/goalhunter/Lookout).

## Host the public demo

The demo is a Docker image that shows the saved GPU analysis of the sample clips
with heads pixelated, runs uploads on CPU, and previews notifications without
sending them (`EAGLE_EYE_PUBLIC=1`).

```powershell
python -m eagleeye.showcase                          # pixelate heads in runs, frames, crops, videos
docker build -t eagle-eye . ; docker run -p 7860:7860 eagle-eye   # try it locally
hf auth login                                        # your own Hugging Face write token
python deploy/deploy_space.py your-name/eagle-eye-ai # creates the Space and uploads
```

Optional Space secrets: `HF_TOKEN` (open VLMs for uploads), `EAGLE_EYE_AUTHOR`.
Licences and rules of use: [docs/RESPONSIBLE_USE.md](docs/RESPONSIBLE_USE.md).

## Tabs

- **Start here**: overview, measured results, one-minute tour.
- **Analyze**: sample clip, upload or live camera/stream. Live frame view and risk
  trace while it runs; then a timeline, incident cards (evidence frame, reasons,
  basis, model summary, play-from-here, confirm / false alarm, send to responders,
  evidence packet), a frame inspector, and
  downloads (run.json, incidents.csv, report.md).
- **Responders**: what an officer's phone shows for any incident, Slack / Teams /
  ntfy / JSON payloads, channel status, send now, and the audit log.
- **Suspect search**: describe a person, or upload a photo. Crops ranked by
  FashionSigLIP similarity, garment colours on the pixels, and the vision model's
  description of that person; each vote shown separately.
- **Moment search**: plain-words search over every sampled frame ("a person lying
  on the ground", "yellow taxi"), filterable by video.
- **Alert match**: paste a campus alert; incidents ranked by shared threat category
  and wording, plus the closest moments in the footage.
- **Evaluation**: re-run or score every labelled clip; precision, recall, false alarms,
  category accuracy and latency, each with counts; the old keyword filter replayed on
  the hackathon's own stored summaries.
- **What changed**: the gap analysis.

## Evaluate from the command line

```powershell
python -m eagleeye.evaluate --provider ollama     # re-analyse all clips, then score
python -m eagleeye.evaluate --provider none       # detector-only baseline
python -m eagleeye.evaluate --score-only          # score saved runs
python -m eagleeye.evaluate --score-only --without-model   # same runs, vision model removed
python -m eagleeye.evaluate --heldout C:/data/scfd --per-class 50 --seed 0   # held-out fight set
python -m pytest -q                               # unit tests
```

## Layout

```
app.py                 Streamlit console
eagleeye/config.py     every threshold, in one place
eagleeye/sampling.py   adaptive frame sampling for files and live sources
eagleeye/detection.py  YOLOv8-pose + ByteTrack, YOLOv8, YOLO-World, drawing
eagleeye/signals.py    deterministic risk signals with reasons
eagleeye/vlm.py        Ollama / OpenAI providers, JSON schema, disk cache
eagleeye/threats.py    taxonomy + negation-aware keyword engine (+ the old filter)
eagleeye/incidents.py  fusion rule and incident grouping
eagleeye/embeddings.py FashionSigLIP (people) and SigLIP 2 (scenes)
eagleeye/index.py      Qdrant index: local or server, idempotent sync
eagleeye/people.py     groups tracker ids into people (never ids seen together)
eagleeye/search.py     person, photo, moment search and alert matching
eagleeye/pipeline.py   orchestration, events, run.json
eagleeye/evaluate.py   labels, metrics, held-out mode, CLI
eagleeye/notify.py     alerts: ntfy, Slack/Teams/Discord/JSON webhooks, email; gate, de-dup, audit log
eagleeye/packet.py     evidence packet (HTML, frames embedded, SHA-256)
eagleeye/watch.py      headless camera watcher that notifies responders
eagleeye/redact.py     head pixelation from pose keypoints (frames, crops, video)
eagleeye/showcase.py   builds the face-pixelated public bundle
eagleeye/warmup.py     downloads every model at image build time
showcase/              the 10 sample clips and their runs, heads pixelated
data/labels.json       video-level labels
Dockerfile, deploy/    public demo image and Hugging Face Space deploy
```

## Limits

Ten clips is a regression check, not a benchmark. Zero-shot gun detection
(YOLO-World) is weak on low-quality CCTV and is weighted below COCO objects. YOLO
often misses people lying down in poor CCTV. People counts come from OSNet re-ID and
are estimates: one person who bends or falls is often split into two.
The output is an aid for a trained responder, not a finding. Head pixelation
depends on the pose model seeing the person; check a bundle before publishing.
The raw sample clips are not in the repository; a fresh clone uses the
pixelated showcase copies.

Original team: Venkata Sai Rahul Unnam, Fardeen Ali Mohammed, Pavankalyan Ghanta,
Kota Meghana, Lakshmi Prasanthi Reddy (Team VisionSentinel).
