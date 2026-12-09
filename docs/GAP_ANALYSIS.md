# What the hackathon build claimed, what its code did, and what v2 does

Source: `github.com/ghantapavan93/Eagle-Eye-AI` (copy of the team repo), its README,
and the hackathon report. Every "old code" row was checked by reading the file named.

## Claims vs. the hackathon code

| # | Claim (README / report) | What the old code actually did | v2 |
|---|---|---|---|
| 1 | "YOLOv8 detects individuals and their actions" | `yolov8n.pt` is in the repo but **never loaded**; no `ultralytics` import anywhere. `requirements.txt` lists `yolov8`, which is not the right package. | YOLOv8 (n or s) with ByteTrack ids on every sampled frame, on GPU when available (`detection.py`). |
| 2 | Frames every 0.25 s, "adaptive per alert context" | Default 1 s. The per-video override is keyed `"database/normal video"`, which never matches a video name, so it never applied. | 0.25 s while the scene moves, 1 s while still; motion measured per frame (`sampling.py`). |
| 3 | Keyword engine with *snatching, stabbing, shoplifting, motor vehicle theft, foul play…* | 10 words: crime, criminal, weapon, gun, robbery, assault, shooting, murder, violence, suspect. **"snatch" is not one**, so the README's own chain-snatch example could not flag on that word. | 8-category taxonomy, ~110 terms with inflections (`snatched`, `robbing`, `kidnapped`) (`threats.py`). |
| 4 | Keyword precision 90%+ | Plain substring test, no negation. On the repo's own 203 stored frame summaries it flags 25, and **5 of those 25 fire only on negated sentences** ("No overt criminal activity is visible"). `"gun"` also matches inside `"begun"`. | Negation scoped to the clause, hedges ("appears to") down-weighted, word boundaries. Unit tests cover each failure class with a control. |
| 5 | "Compare frames against Eagle Alert descriptions" (dual path) | Not wired. `person_detection.py` hard-codes one description, reads the CSV with **mislabelled columns** (`overall_summary` is really the per-frame text), and matches at cosine ≥ 0.15 - which nearly any sentence passes. | *Alert match* tab: paste an alert, incidents ranked by shared threat category + wording. *Suspect search* tab: text or photo, per-person crops ranked by FashionSigLIP similarity (Qdrant), garment colours and the model's description. *Moment search*: SigLIP 2 over every sampled frame. |
| 6 | "Frames with bounding boxes" | No boxes drawn anywhere. | Every sampled frame saved with boxes, track ids and the risk banner. |
| 7 | "Alert with timestamp and visual reference" | Timestamps live only in file names; the dashboard shows no frames. | Each incident: start/end/peak time, evidence frame, reasons, "play from here". |
| 8 | Detection + flagging latency 3-5 s, "real-time" | `generate_img_summaries` starts with `time.sleep(120)` and sleeps 2 s per image; offline batch only. | Measured per frame (decode → decision) and per incident; live webcam / RTSP input. |
| 9 | Human workload reduction ~80% | No measurement code. | Reported per run: share of sampled frames outside any incident. |
| 10 | 15 videos processed | 10 videos in the repo. | Same 10, labelled in `data/labels.json` (8 incident, 2 normal). |
| 11 | Streamlit dashboard of alerts | The "Show only threats" checkbox is never read. The CSV is parsed with the wrong column (`row[2]`, the overall summary, shown as "alerts"); the summary line is commented out. Every video is base64-inlined into one HTML blob. | Tabbed console: Analyze (sample / upload / live), Suspect search, Moment search, Alert match, Evaluation, this page. |
| 12 | `main.py` runs the pipeline | `video_processing` is imported but not called; importing `analysis_llm` **runs its whole batch at import time**; `main.py` unpacks 2 values from a function that returns 4, so it crashes. | `python -m eagleeye.evaluate` and `streamlit run app.py` both run end to end; unit tests (`python -m pytest`). |

## Design changes

1. **Detect, measure, then describe.** Deterministic signals from tracks (running,
   fast approach, close contact while moving, person went from upright to horizontal,
   weapon-like object, loitering, person at a vehicle door) give a 0-100 score with a
   plain-English reason for each point. The vision model is called only when that score
   passes a gate, or on a heartbeat, and is capped per video.
2. **Motion, not stills.** The model gets the last three sampled frames with the same
   track ids drawn on them, so "grabs", "pushes", "runs off" are visible as change.
3. **Structured output.** JSON schema: summary, per-person description (clothing only:
   the prompt forbids guessing race, ethnicity or identity), category from the fixed
   taxonomy, confidence, evidence.
4. **The model explains; the rules decide.** Fusion is written out in `incidents.py`.
   The model can raise an alert alone only when its label and its own wording agree, and
   then never above *elevated*. *High* and *critical* need detector evidence. Every
   incident shows its basis: `signals`, `signals+model`, or `model only`.
5. **Incidents, not frame spam.** Flags within 2 s merge; the peak frame leads the
   evidence.
6. **Human in the loop.** Confirm / false-alarm buttons write `feedback.json` per run,
   the start of a real labelled set.
7. **Evals from day one.** `eagleeye/evaluate.py` and the Evaluation tab score every
   run against labels and print each number with its counts.
8. **Bodies, not boxes.** YOLOv8-pose keypoints give torso angle (falls), wrist
   speed next to another person (strikes), wrists above the head (hands up), and
   someone standing over a person who is down. Without keypoints the old box-shape
   rules still apply.
9. **Open models only, if you want.** Every model has open weights; see
   [OPEN_MODELS.md](OPEN_MODELS.md) for the stack, licences, and the Lookout review.
10. **Free by default.** Local `qwen3.5:4b` through Ollama (vision-capable); OpenAI
   `gpt-4o-mini` is one click away; detector-only mode needs no model at all.

## Known limits (read before quoting any number)

- **Tiny test set**: 8 incident clips, 2 normal. Labels are video-level, from file
  names checked against frames. Treat results as a regression check, not a benchmark.
- **COCO has no gun class.** YOLO-World adds zero-shot "gun", "machete", "crowbar";
  on low-quality CCTV it is unreliable, so it is weighted below COCO knife/bat.
- **People lying down are often missed** by YOLOv8 on low-quality CCTV, which is why
  the capped model-only path exists.
- **A local 4B model is not real time**: ~7-17 s per three-frame description on an
  RTX 3060 laptop. Deterministic flags arrive in well under a second once a frame is
  decoded; descriptions arrive later.
- This is a decision aid for trained responders. It is not a finding of a crime.
