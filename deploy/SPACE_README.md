---
title: Eagle Eye AI
emoji: 🦅
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: true
license: agpl-3.0
short_description: Open-model CCTV alerts and search for first responders
---

# Eagle Eye AI

CCTV that tells first responders what happened, where and why, then lets them
find the person or the moment in plain words. Open-weight models only.

This Space is a public showcase:

- The sample clips show their saved analysis (laptop GPU, qwen3.5:4b).
- Every video, frame and person crop has heads pixelated automatically, then checked by eye.
- Uploads run on a shared CPU, detector-only unless the `HF_TOKEN` secret is set.
- Responder notifications are previewed, never sent.

AI-flagged alerts must be verified on the footage before anyone acts.
Source code, licences and rules of use are in the repository.
