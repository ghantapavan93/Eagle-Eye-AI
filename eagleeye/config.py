"""Run settings for the Eagle Eye pipeline.

Every threshold that decides what a person sees lives here, so a change in
behaviour is a reviewable change to one file.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SHOWCASE_DIR = PROJECT_ROOT / "showcase"


def _has_files(folder: Path, pattern: str) -> bool:
    return folder.is_dir() and any(folder.glob(pattern))


# Raw sample clips are not in the repository; a fresh clone falls back to the
# face-pixelated showcase bundle. The hosted app sets both variables.
VIDEO_DIR = Path(os.getenv("EAGLE_EYE_VIDEO_DIR") or (
    DATA_DIR / "videos" if _has_files(DATA_DIR / "videos", "*.mp4") or not _has_files(SHOWCASE_DIR / "videos", "*.mp4")
    else SHOWCASE_DIR / "videos"))
# New runs are always written here, never into the showcase bundle; when it
# holds no runs yet, load_runs() shows the showcase runs read-only.
RUNS_DIR = Path(os.getenv("EAGLE_EYE_RUNS_DIR") or PROJECT_ROOT / "runs")
SHOWCASE_RUNS = SHOWCASE_DIR / "runs"
# Public mode: read-only showcase for visitors (no keys in the sidebar, no
# outgoing notifications, short CPU-only uploads).
PUBLIC_MODE = os.getenv("EAGLE_EYE_PUBLIC", "").lower() in {"1", "true", "yes"}
# Lite mode: for small free hosts (Streamlit Community Cloud, about 1 GB RAM).
# Nano detectors only; no SigLIP / FashionSigLIP embeddings and no vector
# index, so typed moment search shows saved results and suspect search uses
# garment colours and the model's words. See cloud/README.md.
LITE_MODE = os.getenv("EAGLE_EYE_LITE", "").lower() in {"1", "true", "yes"}
# Shown in the app header and footer; set EAGLE_EYE_AUTHOR to change it.
AUTHOR = os.getenv("EAGLE_EYE_AUTHOR", "Pavankalyan Ghanta")
AUTHOR_URL = os.getenv("EAGLE_EYE_AUTHOR_URL", "https://github.com/ghantapavan93")
CACHE_DIR = PROJECT_ROOT / ".cache"
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_WEIGHTS = MODELS_DIR / "yolov8s.pt"


@dataclass
class Settings:
    # --- Frame sampling -------------------------------------------------
    # The hackathon report promised 0.25 s sampling; the old code used 1 s.
    base_interval_s: float = 0.25
    # When the scene is static, sample less often to save compute.
    idle_interval_s: float = 1.0
    # Fraction of changed pixels (downscaled) above which a scene is "moving".
    motion_threshold: float = 0.015

    # --- Detection ------------------------------------------------------
    yolo_weights: str = str(DEFAULT_WEIGHTS)
    # People come from a pose model (keypoints feed the fall / strike / hands-up
    # signals). Empty string = track people with the object model instead.
    pose_weights: str = str(MODELS_DIR / "yolov8s-pose.pt")
    # Open-vocabulary detector for weapons COCO lacks (gun, machete, crowbar).
    world_weights: str = str(MODELS_DIR / "yolov8s-worldv2.pt")
    open_vocab_weapons: bool = True
    detection_confidence: float = 0.30

    # --- Embeddings (person search, scene search, unique people) --------
    embeddings: bool = True

    # --- Vision-language model -----------------------------------------
    vlm_provider: str = "ollama"  # "ollama" | "openai" | "none"
    vlm_model: str = "qwen3.5:4b"
    # Only frames whose deterministic risk reaches this gate are described.
    vlm_risk_gate: float = 25.0
    # Always describe at least one frame every N seconds, so a threat the
    # motion signals miss can still be named by the model.
    vlm_heartbeat_s: float = 1.5
    vlm_max_calls: int = 12
    # Frames sent per call (current frame plus earlier sampled frames) so the
    # model sees motion, not a single still.
    vlm_context_frames: int = 3

    # --- Fusion and alerting -------------------------------------------
    alert_threshold: float = 55.0
    # Flagged frames closer together than this merge into one incident.
    incident_gap_s: float = 2.0

    # --- Live streams ---------------------------------------------------
    live_max_seconds: float = 60.0
    # Files: stop after this many seconds of video (None = whole file). The
    # public demo uses it to keep CPU uploads short.
    max_seconds: float | None = None

    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
