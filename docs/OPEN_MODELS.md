# Open models only: what Eagle Eye v2 runs, and why

Goal: show that the whole pipeline - detection, behaviour, description, person
search, scene search - can run on open weights on one 6 GB laptop GPU, with no
paid API.

## The stack

| Job | Model | Licence | Why this one |
|---|---|---|---|
| People + body keypoints | YOLOv8s-pose + ByteTrack | AGPL-3.0 (Ultralytics) | Keypoints turn "two boxes near each other" into torso angle, arm swings, raised hands |
| Objects (vehicles, bags, knives, bats) | YOLOv8s (COCO) | AGPL-3.0 | Fast, well understood |
| Weapons COCO lacks (gun, machete, crowbar) | YOLO-World v2 (s) | AGPL-3.0 | Zero-shot words; treated as a weaker signal (30 vs 45) |
| Scene description | Qwen3.5-4B via Ollama (any Ollama vision model) | Apache-2.0 | Fits beside the detectors in 6 GB; JSON-schema output |
| Person appearance (text and photo search, re-ID) | Marqo-FashionSigLIP | Apache-2.0 | Clothing-tuned SigLIP; Marqo report it beats FashionCLIP, which Lookout used |
| Same person across tracker ids | OSNet-x0.25, MSMT17 (torchreid weights, ONNX) | MIT | Trained to tell people apart; 0.9 MB; CPU via onnxruntime |
| Whole-frame search ("someone lying on the ground") | SigLIP 2 base/16-224 | Apache-2.0 | Current open image-text model; Google's own successor to SigLIP |
| Witness wording vs. model wording | all-MiniLM-L6-v2 | Apache-2.0 | Tiny, already on the machine |
| Vector index | Qdrant (local mode, no server) | Apache-2.0 | Same API scales to a server via `QDRANT_URL` |

AGPL note: the Ultralytics weights and library are AGPL-3.0. Fine for a research
demo; a closed commercial product needs an Ultralytics licence or an
Apache-licensed detector (RT-DETR / RF-DETR) swapped in behind `detection.py`.

GPU memory measured on the RTX 3060 laptop (6 GB): Qwen3.5-4B ~3.1 GB in Ollama,
FashionSigLIP + SigLIP 2 ~1.1 GB, three YOLO models a few hundred MB.

## What we took from Lookout (github.com/goalhunter/Lookout)

Lookout is a people-finder: YOLOv8n crops every person at 1 fps, FashionCLIP
embeds the crops, Qdrant stores them, and a Streamlit page searches by text or by
photo. It has no threat logic. Read in full (`backend.py`, `frontend.py`).

| Lookout idea | Adopted as |
|---|---|
| Fashion-tuned CLIP for person crops | Marqo-FashionSigLIP (a stronger successor) in `embeddings.py` |
| Search by uploaded photo | Suspect search → Photo; also "Find elsewhere" on any person in a run |
| Qdrant vector DB | `index.py`, local mode (no Docker), server mode by env var |
| Count unique humans | `people.py`, with a stricter merge rule (below) |

What we did differently, and why:

| Lookout behaviour | Problem | v2 |
|---|---|---|
| Point ids from `enumerate` per upload | A second video overwrites the first video's points | UUID5 of (video, frame, track); re-indexing replaces only that video |
| Re-embeds every file in the crop folder on each upload | Old videos' crops re-uploaded under new ids | Each run stores its own vectors (`people.npy`); index syncs changed runs only |
| Same person if IoU > 0.3 with *anyone ever seen*, or colour histogram > 0.9 | Two people who stand in the same spot, or wear similar colours, merge | Tracker ids + appearance similarity, and never merge ids seen in the same frame |
| 1 fps, no tracking | Misses fast events; no motion | 0.25 s while moving, ByteTrack ids, pose |
| Base64 image in every vector payload | Index bloats | Path only |
| Hard-coded `/home/STUDENTS/...` path in delete | Breaks anywhere else | Paths from `config.py` |
| Timestamp = upload time | Cannot jump to the moment | Seconds into the video, per crop and per frame |
| README says `backend/app.py`, file is `backend.py` | Setup fails as written | README commands run as written |

## Other open projects reviewed (not copied)

- **camiq**, **LensQL-AI**, **visionSearch**, **CamTrace**: frame or segment
  embeddings (CLIP / SigLIP / DINOv2) in FAISS or Qdrant for natural-language
  CCTV search. Same idea as our Moment search; we index only the sampled frames
  the pipeline already looked at, so search costs nothing extra.
- **SharpAI DeepCamera**: local VLM camera agent. Confirms the two-stage design:
  cheap detectors run always, the VLM only on what they surface.
- Fight classifiers on Hugging Face (X3D on CCTV, MobileNetV3 on RWF-2000): their
  own cards report large drops out of domain (one: F1 ~0.54 on another dataset).
  Not added; a fine-tuned clip classifier is the right next step only with our own
  labelled footage.

## Results (10 clips: 8 incident, 2 normal)

Runs: `docs/evals/01_baseline_qwen35-4b_hb3s.json` (before this work),
`02_open_stack_qwen35-4b.json` (pose + open-vocab + embeddings, first run),
`03_open_stack_fixes.json` (after two bug fixes found by reading run 02),
`04_final_qwen35-4b.json` (final code), `05_detector_only.json` (run 04 replayed
with the vision model removed: exact, because sampling and detection never
depend on the model; `python -m eagleeye.evaluate --score-only --without-model`).

| | Baseline (01) | Open stack (02) | + fixes (03) | Final (04) | No vision model (05) |
|---|---|---|---|---|---|
| Incidents caught (recall) | 2/8 | 2/8 | 2/8 | 2/8 | 0/8 |
| False alarms on normal clips | 0/2 | 1/2 | 0/2 | 0/2 | 0/2 |
| Right category | 2/2 | 2/2 | 2/2 | 2/2 | n/a |

Both catches need the vision model: rules alone flag nothing at the alert
threshold, by design (no single rule reaches it without corroboration).

Also tried: **qwen3-vl:4b** (Ollama, Q4_K_M) on the same three-frame kidnap
window. It needed 3,384 prompt tokens (qwen3.5:4b: 826), wrote 4,744 output
tokens in 93 s (qwen3.5:4b: 176 in 13 s), and labelled the restraint "none"
where qwen3.5:4b said "assault". Not adopted on a 6 GB laptop GPU. Its first
attempt also overflowed Ollama's default 4k context, which truncated the JSON;
the provider now asks for an 8k context.

Changed after seeing run 02 (disclosed): (1) `person_down` now needs a visible
torso when the pose model ran - a crowd's partial, wide boxes had been read as
people lying down; (2) negation now carries through a list ("no grabbing,
pushing, falling") and stops at a comma that starts a new clause ("no one
stopped him, he punched"). Both are rule fixes with unit tests, not threshold
changes; no threshold was moved.

What the pose model changed, per clip: in `assualt1` the signals now fire
(person down, someone standing over them, strike motion) and reach 54 against
a threshold of 55 - still a miss. The six misses come from the vision model:
qwen3.5:4b labels its own descriptions "none" at 0.95 confidence even when they
say "grabs the arm and pulls them away" or "restraining a woman". `rob_trim` has
no visible person (the robber is behind a windshield), so a person-gated system
cannot flag it.

Search, checked by hand on `chainsnatch_trim` (3 people, 17 crops):

- "a woman in a pink saree" ranks the right person first across all 10 videos
  (1,214 crops).
- Moment search "a person lying on the ground" returns the victims in
  `assualt1`, `chainsnatch` and `kidnap1` first - two of those frames scored risk
  0 in detection, so search finds what alerting missed.
- FashionSigLIP text->crop cosine: right person 0.05-0.16, others up to 0.08.

Same-person grouping, calibrated on track halves (n=90, same person) vs tracks
seen together (n=2191, different people):

| Model | Same kept | Different merged |
|---|---|---|
| FashionSigLIP @0.90 | 89% | 43% |
| OSNet @0.82 (used) | 68% | 15% |

Neither is good on this footage. OSNet errs toward splitting: in `chainsnatch`
the man who bends over the victim becomes 3 "people" (true count 3, shown 5).

## Held-out test: Surveillance Camera Fight Dataset

The 10 hackathon clips were looked at while building, so they cannot show how
the system does on footage it has never seen. The held-out test uses the
[Surveillance Camera Fight Dataset](https://github.com/seymanurakti/fight-detection-surv-dataset)
(Aktı, Tataroğlu, Ekenel, IPTA 2019; MIT licence from the authors): 300
two-second CCTV clips, 150 fight and 150 non-fight. RWF-2000 was not used: its
authors require a signed research agreement, and the Hugging Face copies are
re-uploads.

Protocol: a fixed random sample of 50 fight + 50 non-fight clips
(`--per-class 50 --seed 0`); pipeline code frozen before the run (SHA-256 of
`eagleeye/*.py` without `evaluate.py`: `a0cad474fa238d16…`, unchanged after);
a fight counts as caught only if flagged as `assault` or `weapon`; nothing was
tuned on these clips.

| | Fights caught | False alarms | Precision | Right category |
|---|---|---|---|---|
| Detectors + rules only (`07_heldout_scfd_detector_only.json`) | 2/50 (4%) | 0/50 | 2/2 | n/a |
| Open stack + qwen3.5:4b (`06_heldout_scfd_qwen35-4b.json`) | 30/50 (60%) | 1/50 (2%) | 30/31 | 29/30 |

- Of the 30 caught fights, 18 had rules and model agreeing, 12 were model only
  (capped at "elevated").
- 2.4 model calls per clip on average; median 4.6 s from frame to flag.
- The one false alarm (`nofi117`) is police-released footage of a crowded shop
  counter that the model described as an altercation. It stays counted.
- Rules alone are deliberately conservative: no single rule reaches the alert
  threshold. In two-second clips the trackers have little history to work with.

Run it: `python -m eagleeye.evaluate --heldout <folder> --per-class 50 --seed 0`.

## Honest limits

- Zero-shot weapon words are unreliable on low-quality CCTV. The open-vocab
  signal is weighted below COCO's knife/bat and is labelled with its confidence.
- People counts are estimates. Pose changes defeat every appearance model tried;
  ids seen in the same frame are never merged, so errors lean to over-counting.
- SigLIP-family models are weak on fine attribute combinations ("red top AND
  blue jeans"); that is why colour checks on pixels and the VLM's own words are
  separate votes.
- Ten hackathon clips are a regression check. The held-out 100 is a real test,
  but small (±~14 points on recall) and of short, fight-dense clips; long
  footage with brief incidents is harder, as the hackathon clips show.
