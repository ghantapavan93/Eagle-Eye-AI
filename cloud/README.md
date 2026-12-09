# Streamlit Community Cloud (free)

The live app in lite mode, sized for the free tier (about 1 GB of RAM, shared CPU).

## Deploy

1. Sign in at <https://share.streamlit.io> with GitHub.
2. **Create app** → *Deploy a public app from GitHub*.
3. Repository `ghantapavan93/Eagle-Eye-AI`, branch `v2`, main file `cloud/streamlit_app.py`.
4. *Advanced settings* → Python 3.12. No secrets are needed.

Every push to `v2` redeploys. An app with no visitors for a while goes to
sleep; the next visitor wakes it in under a minute.

## What lite mode keeps and drops

| Feature | Lite (this host) | Full app |
|---|---|---|
| Saved analyses of the 10 sample clips | ✅ timeline, incidents, frame inspector, evidence packet | ✅ |
| Upload a clip | ✅ first 20 s, YOLOv8n + YOLOv8n-pose on CPU, rules only | ✅ larger models, vision model, GPU |
| Responders: alert preview | ✅ (sending is off in public mode) | ✅ sends |
| Alert match | ✅ categories + MiniLM wording | ✅ plus closest moments |
| Suspect search | ✅ garment colours + model's words | ✅ plus FashionSigLIP and photo search |
| Moment search | Saved results for fixed queries | ✅ any typed query (SigLIP 2 + Qdrant) |
| Open-vocabulary weapons | ❌ | ✅ YOLO-World |

Run locally the same way:

```
EAGLE_EYE_PUBLIC=1 EAGLE_EYE_LITE=1 streamlit run cloud/streamlit_app.py
```
