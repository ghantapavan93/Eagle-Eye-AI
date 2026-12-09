# Responsible use, licences and data

Eagle Eye flags possible incidents in CCTV and helps people search footage.
It is decision support for trained responders. This page lists what it is
allowed to use, what it must not be used for, and how the public demo keeps
to both.

## Rules the software enforces

| Rule | How |
|---|---|
| A person decides | Every alert, push message and evidence packet says "AI-flagged. Verify on the footage before acting." Severity "high" and above needs detector evidence; model-only alerts are capped at "elevated". |
| No identification | No face recognition, no identity, race, ethnicity or age guesses. The vision-model prompt forbids them, and search compares clothing and appearance only. |
| Every alert shows why | Evidence frame, timestamp, measured reasons, the model's words, and the basis (rules, rules + model, or model only). |
| Accountability | Every notification, automatic or by an operator, success or failure, is appended to `runs/dispatch_log.jsonl`. Evidence packets carry SHA-256 hashes of the source video and every frame. |
| Privacy in shared footage | `python -m eagleeye.showcase` pixelates heads in every video, frame and person crop before anything is published. |
| Public demo cannot page anyone | With `EAGLE_EYE_PUBLIC=1` sending is switched off and replaced by a preview; reviews, re-runs and live cameras are disabled; uploads are capped at 25 MB and 30 s. |
| Secrets stay out of code | Notification channels and API keys come from environment variables or Space secrets, never from the visitor's browser. |

Redaction is automatic and depends on the pose model seeing a person. Three
layers reduce misses: the detections saved with the run, a fresh low-confidence
pose pass over every frame and crop, and, in video, each frame also gets the
head boxes of the frames 0.2 s either side, so a face does not flash up on the
odd frame where the detector drops a person. Re-identification vectors are not
published. A person no layer sees can still stay visible: the first bundle
missed a victim's face in kidnap1 because two people were merged into one box.
Check every bundle by eye before you publish it (sample the videos at several
frames a second).

## What it must not be used for

- Identifying people, or matching faces against a watch list.
- Acting against anyone on an alert alone, without a person checking the footage.
- Real-time remote biometric identification in publicly accessible spaces. The
  EU AI Act bans this for law enforcement except in narrow, authorised cases;
  Eagle Eye does not do it and must not be extended to.
- Monitoring people where recording is not lawful or not disclosed. Check local
  CCTV, data-protection (GDPR, state privacy law) and retention rules first.

Search by clothing is still personal data processing where people can be
identified from footage. A deployment needs a lawful basis, signage, a
retention period and access control. Under the EU AI Act, AI used by law
enforcement to assess people is likely high-risk and needs a risk assessment
and human oversight before use.

## Licences

| Component | Licence | What it means here |
|---|---|---|
| Ultralytics YOLOv8 (pose, detect, YOLO-World) code and weights | **AGPL-3.0** | Anyone who uses the app over a network must be able to get the source. That is why this repository is licensed AGPL-3.0 (see `LICENSE`). Closed-source commercial use needs an Ultralytics Enterprise licence. |
| OpenAI CLIP (YOLO-World text encoder, Ultralytics fork) | MIT | Credit kept. |
| Qwen3.5-4B (local, via Ollama) | Apache-2.0 | Free to use and host. |
| Qwen2.5-VL-7B-Instruct (optional, Hugging Face) | Apache-2.0 | Free to use; inference billed by the provider. |
| SigLIP 2 base (google) | Apache-2.0 | |
| Marqo-FashionSigLIP | Apache-2.0 | |
| all-MiniLM-L6-v2 | Apache-2.0 | |
| OSNet x0.25 MSMT17 (torchreid weights, kornia ONNX export) | MIT (torchreid) | |
| Qdrant client, Streamlit, OpenCV, PyTorch | Apache-2.0 / BSD | |
| ffmpeg via imageio-ffmpeg (video re-encoding) | LGPL/GPL build, used as a separate program | Not linked into the app. |

## Data

| Data | Source | Licence | Shared publicly? |
|---|---|---|---|
| 10 sample clips | GradInnoHack 2025 Eagle Eye repository | Not stated; some are staged or stock footage, some are real CCTV | Only as head-pixelated copies in `showcase/`. The originals are not in the repository. |
| Surveillance Camera Fight Dataset | Aktı, Tataroğlu, Ekenel, IPTA 2019 | MIT (from the authors); the clips come from YouTube | No. Used only for the held-out evaluation; download it from the authors. |
| RWF-2000 | Cheng et al. | Research agreement required | Not used. |

If you own footage in the sample set and want it removed, open an issue and
it will be removed from the showcase.
